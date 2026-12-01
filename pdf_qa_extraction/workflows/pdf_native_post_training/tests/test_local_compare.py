"""Offline tests for local Ollama/MLX comparison runner and provider hardening.

scan-secrets: allow-file (deliberately exercises private, internal, and cloud
metadata SSRF host fixtures to verify fail-closed loopback enforcement).

All tests are completely offline and pure CPU: zero network calls, zero model
downloads, and no ``torch`` or ``mlx_lm`` dependencies required.
"""
from __future__ import annotations

import http.client
import io
import json
import os
import sys
import urllib.request
import urllib.response

import pytest
import yaml

from pdf_qa.local_presets import LOCAL_PRESETS, LoopbackOnlyError
from pdf_qa.policy import PDFQuarantined
from workflows.pdf_native_post_training import cook_demo as CD
from workflows.pdf_native_post_training import local_compare as LC
from workflows.pdf_native_post_training.benchmarks.pdf_native import run_arms as RA
from workflows.pdf_native_post_training.providers import (
    Generation,
    LiveOllamaProvider,
    LocalMLXProvider,
    ProviderError,
    _NoRedirectHandler,
)

_ALL_PRESET_IDS = [
    "ollama-qwen3.5",
    "ollama-gemma4",
    "mlx-qwen3.5",
    "mlx-gemma4",
]
_SYNTHETIC_PDF = os.path.join(
    LC._WF_DIR, "public_finance_demo", "docs", "finance_report_v1.pdf"
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakeOpener:
    def __init__(self, payload: dict):
        self._payload = payload
        self.requests: list[urllib.request.Request] = []
        self.timeouts: list[object] = []

    def open(self, req: urllib.request.Request, timeout=None) -> _FakeHTTPResponse:
        self.requests.append(req)
        self.timeouts.append(timeout)
        return _FakeHTTPResponse(self._payload)


class _FakeHTTP302Handler(urllib.request.HTTPHandler):
    """Offline HTTPHandler replacement returning HTTP 302 to a metadata IP."""

    def http_open(self, req: urllib.request.Request):
        headers = http.client.HTTPMessage()
        headers["Location"] = "http://169.254.169.254/latest/meta-data/"
        resp = urllib.response.addinfourl(
            io.BytesIO(b""),
            headers,
            req.full_url,
            code=302,
        )
        resp.msg = "Found"
        return resp


# --------------------------------------------------------------------------- #
# a. LiveOllamaProvider hardening                                             #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad_host",
    [
        "http://169.254.169.254",
        "http://10.0.0.1:11434",
        "http://example.com:11434",
    ],
)
def test_live_ollama_rejects_non_loopback_host(monkeypatch, bad_host):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    with pytest.raises(LoopbackOnlyError):
        LiveOllamaProvider(model="qwen3.5:9b", host=bad_host)


@pytest.mark.parametrize(
    "bad_host",
    [
        "http://169.254.169.254",
        "http://10.0.0.1:11434",
        "http://example.com:11434",
    ],
)
def test_live_ollama_rejects_non_loopback_ollama_host_env(monkeypatch, bad_host):
    monkeypatch.setenv("OLLAMA_HOST", bad_host)
    with pytest.raises(LoopbackOnlyError):
        LiveOllamaProvider(model="qwen3.5:9b")


def test_no_redirect_handler_blocks_302_directly_and_via_opener(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", method="POST")

    # Direct invocation of _NoRedirectHandler.redirect_request
    with pytest.raises(LoopbackOnlyError, match="redirect"):
        _NoRedirectHandler().redirect_request(
            req,
            None,
            302,
            "Found",
            {"Location": "http://169.254.169.254/latest/meta-data/"},
            "http://169.254.169.254/latest/meta-data/",
        )

    # End-to-end through real urllib.request.build_opener with a 302 handler (offline)
    opener = urllib.request.build_opener(_FakeHTTP302Handler(), _NoRedirectHandler())
    provider = LiveOllamaProvider(
        model="qwen3.5:9b",
        host="http://127.0.0.1:11434",
        opener=opener,
    )
    with pytest.raises(LoopbackOnlyError, match="redirect"):
        provider.complete_prompt("2024년 연간 매출액은?")


def test_live_ollama_default_opener_installs_no_redirect_handler(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    seen_handlers = []
    fake_opener = _FakeOpener({"response": "ok"})

    def _spy_build_opener(*handlers):
        seen_handlers.extend(handlers)
        return fake_opener

    monkeypatch.setattr(urllib.request, "build_opener", _spy_build_opener)
    provider = LiveOllamaProvider(model="qwen3.5:9b")
    assert provider.complete_prompt("ping") == "ok"
    assert any(isinstance(h, _NoRedirectHandler) for h in seen_handlers)


def test_live_ollama_complete_and_generate_with_context_via_fake_opener(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    fake_opener = _FakeOpener({"response": "  1,250억 원입니다.\n"})
    provider = LiveOllamaProvider(
        model="qwen3.5:9b",
        host="http://127.0.0.1:11434",
        opener=fake_opener,
    )

    ans1 = provider.complete_prompt("단독 프롬프트", system="SYS", max_tokens=32)
    assert ans1 == "1,250억 원입니다."
    assert len(fake_opener.requests) == 1
    req1 = fake_opener.requests[0]
    assert req1.full_url == "http://127.0.0.1:11434/api/generate"
    assert req1.get_method() == "POST"
    body1 = json.loads(req1.data.decode("utf-8"))
    assert body1 == {
        "model": "qwen3.5:9b",
        "prompt": "단독 프롬프트",
        "stream": False,
        "system": "SYS",
        "options": {"num_predict": 32, "temperature": 0},
    }

    ans2 = provider.generate_with_context(
        "2024년 연간 매출액은?",
        "연간 매출액은 1,250억 원",
        system="EVAL_SYS",
        max_new_tokens=64,
    )
    assert ans2 == "1,250억 원입니다."
    assert len(fake_opener.requests) == 2
    req2 = fake_opener.requests[1]
    assert req2.full_url == "http://127.0.0.1:11434/api/generate"
    assert req2.get_method() == "POST"
    body2 = json.loads(req2.data.decode("utf-8"))
    assert body2["prompt"] == "[문맥]\n연간 매출액은 1,250억 원\n\n[질문]\n2024년 연간 매출액은?"
    assert body2["system"] == "EVAL_SYS"
    assert body2["options"] == {"num_predict": 64, "temperature": 0}


# --------------------------------------------------------------------------- #
# b. LocalMLXProvider lazy loading & mocked runner                            #
# --------------------------------------------------------------------------- #
def test_local_mlx_provider_construction_is_lazy(monkeypatch):
    monkeypatch.delitem(sys.modules, "mlx_lm", raising=False)
    provider = LocalMLXProvider(model="mlx-community/Qwen3.5-4B-Instruct-4bit")
    assert "mlx_lm" not in sys.modules
    assert provider._loaded is None

    with pytest.raises(ValueError):
        LocalMLXProvider(model="   ")


def test_local_mlx_provider_missing_mlx_lm_raises_provider_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    provider = LocalMLXProvider(model="mlx-community/Qwen3.5-4B-Instruct-4bit")
    with pytest.raises(ProviderError) as exc:
        provider.generate_with_context("2024년 연간 매출액은?", "연간 매출액은 1,250억 원")
    msg = str(exc.value)
    assert "pdf_qa_extraction[mlx]" in msg
    assert "Apple Silicon" in msg


def test_local_mlx_provider_mocked_runner_formats_prompts_and_generates():
    calls = []

    def _runner(*, prompt, system, max_tokens, model):
        calls.append(
            {
                "prompt": prompt,
                "system": system,
                "max_tokens": max_tokens,
                "model": model,
            }
        )
        return "  1,250억 원입니다.\n" if "[문맥]" in prompt else "  문서에서 확인할 수 없습니다. "

    provider = LocalMLXProvider(
        model="mlx-community/gemma-4-e4b-it-4bit",
        runner=_runner,
        max_tokens=48,
    )

    rag_out = provider.generate_with_context(
        "매출액은?",
        "연간 매출액은 1,250억 원",
        system="SYS",
        max_new_tokens=32,
    )
    assert rag_out == "1,250억 원입니다."
    assert calls[-1] == {
        "prompt": "[문맥]\n연간 매출액은 1,250억 원\n\n[질문]\n매출액은?",
        "system": "SYS",
        "max_tokens": 32,
        "model": "mlx-community/gemma-4-e4b-it-4bit",
    }

    closed_out = provider.generate_with_context("매출액은?", "   ")
    assert closed_out == "문서에서 확인할 수 없습니다."
    assert calls[-1]["prompt"] == "[질문]\n매출액은?"
    assert calls[-1]["max_tokens"] == 48

    gen = provider.generate("매출액은?", "연간 매출액은 1,250억 원")
    assert isinstance(gen, Generation)
    assert gen.answer == "1,250억 원입니다."
    assert gen.generation_mode == "live_local"
    assert gen.qa_id.startswith("mlx-")


# --------------------------------------------------------------------------- #
# c. Evidence isolation & output-dir safety                                   #
# --------------------------------------------------------------------------- #
def test_assert_safe_out_dir_blocks_protected_trees_and_allows_tmp(tmp_path):
    hist_root = os.path.join(
        LC._WF_DIR, "benchmarks", "pdf_native", "historical_final"
    )
    hist_v1 = os.path.join(hist_root, "v1")
    hist_nested = os.path.join(hist_v1, "custom_run")
    quant_root = os.path.join(LC._PKG_ROOT, "quantization")
    quant_results = os.path.join(quant_root, "results")

    for forbidden in (hist_root, hist_v1, hist_nested, quant_root, quant_results, "", "   "):
        with pytest.raises(ValueError):
            LC._assert_safe_out_dir(forbidden)

    safe_dir = tmp_path / "local_compare_out"
    assert LC._assert_safe_out_dir(str(safe_dir)) == os.path.abspath(str(safe_dir))


# --------------------------------------------------------------------------- #
# d. Dry-run end-to-end & CLI guards                                          #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset_id", _ALL_PRESET_IDS)
def test_compare_on_regression_dry_run_all_presets(monkeypatch, tmp_path, preset_id):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    out_dir = tmp_path / f"dry_{preset_id}"

    result = LC.compare_on_regression(
        preset_name=preset_id,
        out_dir=str(out_dir),
        limit=5,
        dry_run=True,
    )

    assert result["run_kind"] == "local_comparison"
    assert result["evidence_tier"] == "dry_run"
    assert result["is_a100_historical_evidence"] is False
    assert result["mode"] == "regression"
    assert result["preset"]["preset_id"] == preset_id
    assert result["n_examples"] == 5
    assert result["retriever"]["kind"] == "bm25"
    assert result["retriever"]["n_docs"] > 0
    assert len(result["sample_bm25_hits"]) >= 1
    assert all("element_id" in h and "score" in h for h in result["sample_bm25_hits"])
    assert not out_dir.exists()


@pytest.mark.parametrize("preset_id", _ALL_PRESET_IDS)
def test_cli_dry_run_all_presets(monkeypatch, tmp_path, capsys, preset_id):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    out_dir = tmp_path / f"cli_dry_{preset_id}"

    rc = LC.main(
        [
            "--preset",
            preset_id,
            "--out-dir",
            str(out_dir),
            "--limit",
            "4",
            "--dry-run",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload["evidence_tier"] == "dry_run"
    assert payload["is_a100_historical_evidence"] is False
    assert payload["preset"]["preset_id"] == preset_id
    assert len(payload["sample_bm25_hits"]) >= 1
    assert not out_dir.exists()


@pytest.mark.parametrize(
    "bad_host",
    [
        "http://169.254.169.254:11434",
        "http://10.0.0.1:11434",
        "http://example.com:11434",
    ],
)
def test_cli_rejects_ssrf_host_even_on_dry_run(monkeypatch, capsys, bad_host):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    rc = LC.main(
        [
            "--preset",
            "ollama-qwen3.5",
            "--host",
            bad_host,
            "--dry-run",
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2
    assert err.strip()


def test_cli_list_presets_prints_all_four(capsys):
    rc = LC.main(["--list-presets"])
    out = capsys.readouterr().out
    assert rc == 0
    for preset_id in _ALL_PRESET_IDS:
        assert preset_id in out


# --------------------------------------------------------------------------- #
# e. Full offline RAG vs Closed-book vs cook-demo SFT integration             #
# --------------------------------------------------------------------------- #
def test_full_offline_rag_vs_closed_book_vs_cook_demo_sft(tmp_path):
    # 1. Simulate `pdf2llm cook-demo` handoff directory cleanly without torch
    cook_dir = tmp_path / "cook_demo"
    cook_dir.mkdir(parents=True, exist_ok=True)
    msg_rows = CD.build_messages_rows(CD._DEFAULT_TRAIN, limit=8)
    assert len(msg_rows) == 8
    CD.write_messages(msg_rows, str(cook_dir / "_train.messages.jsonl"))
    (cook_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}),
        encoding="utf-8",
    )

    # 2. Build deterministic mocked MLX runner (answers accurately with [문맥], abstains without)
    eval_rows = RA.load_eval_rows()[:8]
    gold_by_question = {r["question"]: r["answer"] for r in eval_rows}

    def _extract_question(prompt: str) -> str:
        if "[질문]\n" in prompt:
            return prompt.split("[질문]\n", 1)[1].strip()
        return prompt.strip()

    def _base_mlx_runner(*, prompt, system, max_tokens, model):
        if "[문맥]" not in prompt:
            return "문서에서 확인할 수 없습니다."
        q = _extract_question(prompt)
        return gold_by_question.get(q, "문서에서 확인할 수 없습니다.")

    base_provider = LocalMLXProvider(
        model=LOCAL_PRESETS["mlx-qwen3.5"].model,
        runner=_base_mlx_runner,
    )

    def _sft_gfn(items):
        out = []
        for it in items:
            if (it.get("context") or "").strip():
                out.append(
                    gold_by_question.get(it["question"], "문서에서 확인할 수 없습니다.")
                )
            else:
                out.append("문서에서 확인할 수 없습니다.")
        return out

    # 3. Execute full offline 4-arm comparison
    out_dir = tmp_path / "out"
    summary = LC.compare_on_regression(
        preset_name="mlx-qwen3.5",
        sft_model=str(cook_dir),
        out_dir=str(out_dir),
        limit=len(eval_rows),
        max_new_tokens=32,
        dry_run=False,
        provider_override=base_provider,
        sft_generate_fn_override=_sft_gfn,
    )

    # 4. Verify output files, schema, metrics, comparisons, cook-demo metadata, and path safety
    summary_path = out_dir / "local_compare_summary.json"
    report_path = out_dir / "local_compare_report.md"
    assert summary_path.is_file()
    assert report_path.is_file()

    assert summary["run_kind"] == "local_comparison"
    assert summary["evidence_tier"] == "local_unverified_hardware"
    assert summary["is_a100_historical_evidence"] is False
    assert summary["preset"]["preset_id"] == "mlx-qwen3.5"

    expected_arms = (
        "local_closed_book",
        "local_bm25_rag",
        "local_sft_closed_book",
        "local_sft_bm25_rag",
    )
    for arm in expected_arms:
        assert arm in summary["arms"]
        assert summary["arms"][arm]["status"] == "measured"
        per_ex_path = out_dir / "per_example" / f"{arm}.jsonl"
        assert per_ex_path.is_file()
        lines = [ln for ln in per_ex_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == len(eval_rows)

    assert (
        summary["arms"]["local_bm25_rag"]["metrics"]["f1"]
        > summary["arms"]["local_closed_book"]["metrics"]["f1"]
    )
    assert "rag_vs_closed_book" in summary["comparisons"]
    assert "sft_rag_vs_base_rag" in summary["comparisons"]
    assert summary["comparisons"]["rag_vs_closed_book"]["f1"]["delta"] > 0

    assert summary["sft_model"] is not None
    assert summary["sft_model"]["exists"] is True
    assert summary["sft_model"]["has_config"] is True
    assert summary["sft_model"]["has_cook_messages"] is True

    summary_text = summary_path.read_text(encoding="utf-8")
    report_text = report_path.read_text(encoding="utf-8")
    for text in (summary_text, report_text):
        assert "/Users/" not in text
        assert str(tmp_path) not in text
        assert str(cook_dir) not in text


# --------------------------------------------------------------------------- #
# f. Custom PDF comparison (compare_on_pdf)                                   #
# --------------------------------------------------------------------------- #
def test_compare_on_pdf_dry_run(monkeypatch, tmp_path):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert os.path.isfile(_SYNTHETIC_PDF)
    out_dir = tmp_path / "pdf_dry_out"

    result = LC.compare_on_pdf(
        _SYNTHETIC_PDF,
        ["매출액은?"],
        preset_name="ollama-qwen3.5",
        out_dir=str(out_dir),
        dry_run=True,
    )

    assert result["run_kind"] == "local_comparison"
    assert result["evidence_tier"] == "dry_run"
    assert result["is_a100_historical_evidence"] is False
    assert result["mode"] == "custom_pdf"
    assert result["pdf_name"] == "finance_report_v1.pdf"
    assert result["n_pages"] >= 1
    assert result["n_elements"] >= 1
    assert len(result["sample_bm25_hits"]) >= 1
    assert not out_dir.exists()


def test_compare_on_pdf_cli_with_mocked_provider(monkeypatch, tmp_path, capsys):
    assert os.path.isfile(_SYNTHETIC_PDF)
    out_dir = tmp_path / "pdf_cli_out"

    def _pdf_runner(*, prompt, system, max_tokens, model):
        if "[문맥]" in prompt:
            return "1,250억 원입니다."
        return "문서에서 확인할 수 없습니다."

    monkeypatch.setattr(
        LC,
        "build_provider_from_preset",
        lambda preset_info, **kw: LocalMLXProvider(
            model=preset_info["model"],
            runner=_pdf_runner,
        ),
    )

    rc = LC.main(
        [
            "--preset",
            "mlx-qwen3.5",
            "--pdf",
            _SYNTHETIC_PDF,
            "-q",
            "매출액은?",
            "--out-dir",
            str(out_dir),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "local_closed_book" in out
    assert "local_bm25_rag" in out
    assert "1,250억 원" in out

    summary_path = out_dir / "local_compare_summary.json"
    report_path = out_dir / "local_compare_report.md"
    assert summary_path.is_file()
    assert report_path.is_file()

    summary_text = summary_path.read_text(encoding="utf-8")
    report_text = report_path.read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    assert summary["run_kind"] == "local_comparison"
    assert summary["evidence_tier"] == "local_unverified_hardware"
    assert summary["is_a100_historical_evidence"] is False
    assert summary["mode"] == "custom_pdf"
    assert summary["pdf_name"] == "finance_report_v1.pdf"
    assert summary["n_pages"] >= 1
    assert summary["n_elements"] >= 1
    assert len(summary["results"]) == 1
    row = summary["results"][0]
    assert row["question"] == "매출액은?"
    assert row["answers"]["local_closed_book"] == "문서에서 확인할 수 없습니다."
    assert row["answers"]["local_bm25_rag"] == "1,250억 원입니다."
    assert len(row["retrieved_citations"]) >= 1
    assert "/Users/" not in summary_text
    assert "/Users/" not in report_text
    assert str(tmp_path) not in summary_text
    assert str(tmp_path) not in report_text


def test_compare_on_pdf_rejects_fake_non_pdf_via_quarantine(tmp_path):
    fake_pdf = tmp_path / "not_a_real.pdf"
    fake_pdf.write_bytes(b"NOT A REAL PDF FILE - invalid magic header\n")

    with pytest.raises(PDFQuarantined):
        LC.compare_on_pdf(
            str(fake_pdf),
            ["매출액은?"],
            preset_name="mlx-qwen3.5",
            out_dir=str(tmp_path / "quarantine_out"),
            dry_run=True,
        )

    rc = LC.main(
        [
            "--preset",
            "mlx-qwen3.5",
            "--pdf",
            str(fake_pdf),
            "-q",
            "매출액은?",
            "--out-dir",
            str(tmp_path / "quarantine_cli_out"),
            "--dry-run",
        ]
    )
    assert rc == 1


# --------------------------------------------------------------------------- #
# g. Preset YAML configs validity                                             #
# --------------------------------------------------------------------------- #
def test_preset_yaml_configs_are_valid_and_match_registry():
    configs_dir = os.path.join(LC._WF_DIR, "configs")
    expected_files = [
        "preset-ollama-qwen35.yaml",
        "preset-ollama-gemma4.yaml",
        "preset-mlx-qwen35.yaml",
        "preset-mlx-gemma4.yaml",
    ]
    discovered = sorted(
        f for f in os.listdir(configs_dir) if f.startswith("preset-") and f.endswith(".yaml")
    )
    assert discovered == sorted(expected_files)

    seen_presets = set()
    for fname in expected_files:
        path = os.path.join(configs_dir, fname)
        with open(path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        assert isinstance(cfg, dict)
        preset_id = cfg["preset"]
        assert preset_id in LOCAL_PRESETS
        preset = LOCAL_PRESETS[preset_id]
        assert cfg["backend"] == preset.backend
        assert cfg["model"] == preset.model
        assert cfg["family"] == preset.family
        assert cfg["policy"] == "restricted_local_only"
        assert cfg["evidence_tier"] == "local_unverified_hardware"
        assert cfg["is_a100_historical_evidence"] is False
        seen_presets.add(preset_id)

    assert seen_presets == set(LOCAL_PRESETS.keys())


# --------------------------------------------------------------------------- #
# h. Proxy bypass prevention & caller-relative CLI path resolution            #
# --------------------------------------------------------------------------- #
def test_ollama_default_opener_ignores_http_proxy(monkeypatch):
    """HTTP_PROXY/HTTPS_PROXY must NEVER redirect loopback Ollama payloads."""
    import http.client

    monkeypatch.setenv("HTTP_PROXY", "http://evil-proxy.example:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://evil-proxy.example:8080")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    seen_hosts = []

    class _FakeResp:
        status = 200
        code = 200
        reason = "OK"
        headers = None
        msg = None

        def __init__(self):
            import email.message
            self.headers = email.message.Message()
            self.msg = self.headers
            self._buf = io.BytesIO(json.dumps({"response": "ok"}).encode("utf-8"))

        def info(self):
            return self.headers

        def read(self, amt=None):
            return self._buf.read() if amt is None else self._buf.read(amt)

        def readline(self, amt=-1):
            return self._buf.readline(amt)

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_request(self, method, url, body=None, headers=None, **kw):
        seen_hosts.append((self.host, self.port, url))

    monkeypatch.setattr(http.client.HTTPConnection, "request", _fake_request)
    monkeypatch.setattr(
        http.client.HTTPConnection,
        "getresponse",
        lambda self: _FakeResp(),
    )

    provider = LiveOllamaProvider(model="qwen3.5:9b", host="http://127.0.0.1:11434")
    ans = provider.complete_prompt("secret pdf content")
    assert ans == "ok"
    assert seen_hosts == [("127.0.0.1", 11434, "/api/generate")]


def test_cli_local_compare_resolves_relative_pdf_from_caller_cwd(monkeypatch, tmp_path):
    """Caller-relative --pdf / --out-dir must resolve against caller cwd before cwd=_PKG_ROOT."""
    import shutil
    from pdf_qa import cli as pdf_cli

    pdf_copy = tmp_path / "my_report.pdf"
    shutil.copyfile(_SYNTHETIC_PDF, pdf_copy)
    monkeypatch.chdir(tmp_path)

    captured = {}

    def _fake_call(cmd, cwd=None, env=None):
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        return 0

    monkeypatch.setattr(pdf_cli.subprocess, "call", _fake_call)
    rc = pdf_cli.main(
        [
            "local-compare",
            "--preset",
            "ollama-qwen3.5",
            "--pdf",
            "my_report.pdf",
            "--out-dir",
            "rel_out",
            "-q",
            "매출액은?",
            "--dry-run",
        ]
    )
    assert rc == 0
    cmd = captured["cmd"]
    assert cmd[cmd.index("--pdf") + 1] == os.path.abspath(str(pdf_copy))
    assert cmd[cmd.index("--out-dir") + 1] == os.path.abspath(str(tmp_path / "rel_out"))

