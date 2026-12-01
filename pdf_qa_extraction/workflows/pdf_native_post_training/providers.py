"""Generation providers for the workflow.

Only the recorded-replay provider runs in the credential-free default path. Any
cloud/live provider MUST be gated by :func:`pdf_qa.policy.guard_provider_call`
before construction; see :class:`LiveOllamaProvider` (loopback-only) and
:class:`LocalMLXProvider` (on-device Apple Silicon) which are local-only.
"""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from pdf_qa.local_presets import LoopbackOnlyError, validate_loopback_url

from .prompts import build_generation_prompt, prompt_sha256


class ProviderError(Exception):
    pass


@dataclass
class Generation:
    answer: str
    evidence: List[dict]
    category: str
    answerable: bool
    qa_id: str
    generation_mode: str


def _format_context_prompt(question: str, context: str) -> str:
    """Format a user prompt with optional BM25 context using the eval framing."""
    if (context or "").strip():
        return f"[문맥]\n{context}\n\n[질문]\n{question}"
    return f"[질문]\n{question}"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect handler preventing SSRF hops off loopback."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise LoopbackOnlyError(
            "HTTP redirects are forbidden for local Ollama endpoints (SSRF protection)"
        )


class RecordedReplayProvider:
    """Deterministic provider: replays recorded generations by prompt hash.

    No network, no credentials. Raises if a prompt was not recorded, so a replay
    run can never silently fall back to a live call.
    """

    name = "recorded-replay"
    generation_mode = "recorded_replay"

    def __init__(self, records: List[dict]):
        self._by_hash: Dict[str, dict] = {}
        self._by_qid: Dict[str, dict] = {}
        for r in records:
            h = (r.get("generation") or {}).get("prompt_sha256")
            if h:
                self._by_hash[h] = r
            self._by_qid[r["qa_id"]] = r

    @classmethod
    def from_jsonl(cls, path: str) -> "RecordedReplayProvider":
        with open(path, encoding="utf-8") as fh:
            recs = [json.loads(line) for line in fh if line.strip()]
        return cls(recs)

    def recorded_questions(self) -> List[dict]:
        return list(self._by_qid.values())

    def generate(self, question: str, document_text: str) -> Generation:
        prompt = build_generation_prompt(question, document_text)
        h = prompt_sha256(prompt)
        rec = self._by_hash.get(h)
        if rec is None:
            raise ProviderError(
                f"no recorded generation for prompt hash {h[:12]}… "
                "(replay is deterministic; rebuild the fixture if inputs changed)"
            )
        return Generation(
            answer=rec["answer"],
            evidence=rec.get("evidence", []),
            category=rec.get("category", "single_fact"),
            answerable=rec.get("answerable", True),
            qa_id=rec["qa_id"],
            generation_mode=self.generation_mode,
        )


class LiveOllamaProvider:
    """Local loopback-only Ollama provider (no raw-content egress).

    Requires a running local Ollama daemon. Enforces loopback-only host
    validation on construction and forbids HTTP redirects (SSRF protection).
    """

    name = "ollama"
    generation_mode = "live"

    def __init__(
        self,
        model: str = "qwen2.5:0.5b",
        host: Optional[str] = None,
        *,
        opener: Optional[Any] = None,
        timeout: int = 120,
    ):
        self.model = model
        raw_host = host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
        self.host = validate_loopback_url(raw_host)
        self._opener = opener
        self.timeout = timeout

    def complete_prompt(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        if system is not None:
            payload["system"] = system
        if max_tokens is not None:
            payload["options"] = {
                "num_predict": int(max_tokens),
                "temperature": 0,
            }

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.host.rstrip("/") + "/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = (
            self._opener
            if self._opener is not None
            else urllib.request.build_opener(
                urllib.request.ProxyHandler({}),
                _NoRedirectHandler(),
            )
        )
        with opener.open(req, timeout=self.timeout) as resp:
            raw = resp.read()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        out = json.loads(raw)
        return str(out.get("response", "")).strip()

    def generate_with_context(
        self,
        question: str,
        context: str,
        *,
        system: Optional[str] = None,
        max_new_tokens: int = 64,
    ) -> str:
        user_prompt = _format_context_prompt(question, context)
        return self.complete_prompt(
            user_prompt,
            system=system,
            max_tokens=max_new_tokens,
        )

    def generate(self, question: str, document_text: str) -> Generation:  # pragma: no cover - needs daemon
        prompt = build_generation_prompt(question, document_text)
        answer = self.complete_prompt(prompt)
        return Generation(
            answer=answer,
            evidence=[],  # live generations require downstream evidence grounding
            category="single_fact",
            answerable=True,
            qa_id="live-" + prompt_sha256(prompt)[:12],
            generation_mode=self.generation_mode,
        )


class LocalMLXProvider:
    """On-device Apple Silicon MLX provider (lazy mlx-lm import, no egress)."""

    name = "mlx"
    generation_mode = "live_local"

    def __init__(
        self,
        model: str = "mlx-community/Qwen3.5-4B-Instruct-4bit",
        *,
        runner: Optional[Callable[..., str]] = None,
        max_tokens: int = 64,
    ):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("MLX model identifier must be a non-empty string")
        self.model = model.strip()
        self._runner = runner
        self.max_tokens = int(max_tokens)
        self._loaded: Optional[tuple[Any, Any]] = None

    def _ensure_loaded(self):
        try:
            from mlx_lm import generate, load  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ProviderError(
                'Apple Silicon MLX backend requires optional mlx-lm (macOS arm64 only): '
                'pip install -e "pdf_qa_extraction[mlx]"'
            ) from exc

        if self._loaded is None:
            model_obj, tokenizer = load(self.model)
            self._loaded = (model_obj, tokenizer)
        model_obj, tokenizer = self._loaded
        return model_obj, tokenizer, generate

    def generate_with_context(
        self,
        question: str,
        context: str,
        *,
        system: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        user_prompt = _format_context_prompt(question, context)
        mnt = int(max_new_tokens if max_new_tokens is not None else self.max_tokens)
        if self._runner is not None:
            return str(
                self._runner(
                    prompt=user_prompt,
                    system=system,
                    max_tokens=mnt,
                    model=self.model,
                )
                or ""
            ).strip()

        model_obj, tokenizer, mlx_generate = self._ensure_loaded()
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_prompt})

        apply_chat = getattr(tokenizer, "apply_chat_template", None)
        rendered: Optional[str] = None
        if callable(apply_chat):
            try:
                rendered = apply_chat(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except (TypeError, ValueError, AttributeError):
                rendered = None
        if not rendered:
            rendered = (f"{system}\n\n" if system else "") + user_prompt

        out = mlx_generate(model_obj, tokenizer, prompt=rendered, max_tokens=mnt)
        return str(out or "").strip()

    def generate(self, question: str, document_text: str) -> Generation:
        prompt = build_generation_prompt(question, document_text)
        answer = self.generate_with_context(question, document_text)
        return Generation(
            answer=answer,
            evidence=[],
            category="single_fact",
            answerable=True,
            qa_id="mlx-" + prompt_sha256(prompt)[:12],
            generation_mode=self.generation_mode,
        )
