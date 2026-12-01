"""Local PDF BM25 RAG vs Closed-book vs Local SFT comparison runner.

Runs local inference presets (loopback Ollama or Apple Silicon MLX) against
either the committed public regression fixture or a user-supplied PDF, with
optional comparison against a locally cooked SFT directory or HF checkpoint.

Evidence isolation:
  * Outputs are written strictly under ``runs/`` (default
    ``runs/local_compare/<run_id>``) or an explicit safe ``--out-dir``.
  * Writing inside ``historical_final`` or the ``quantization`` package tree
    is refused fail-closed.
  * Every emitted summary/report marks ``evidence_tier`` explicitly as
    ``local_unverified_hardware`` (or ``dry_run``) and
    ``is_a100_historical_evidence: false`` so local runs are never conflated
    with the committed A100 3-seed 6-arm benchmark.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from pdf_qa.local_presets import (
    LoopbackOnlyError,
    format_presets_table,
    resolve_local_preset,
)
from pdf_qa.policy import (
    DocumentPolicy,
    PDFQuarantined,
    guard_provider_call,
    inspect_pdf,
)
from pdf_qa.provenance import parse_pdf
from pdf_qa.retrieval import BM25Index, Retriever
from pdf_qa.run_bundle import new_run_id
from workflows.pdf_native_post_training.benchmarks.pdf_native import run_arms as RA

from .providers import LiveOllamaProvider, LocalMLXProvider, ProviderError

_WF_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.abspath(os.path.join(_WF_DIR, "..", ".."))

_HONESTY_NOTES: List[str] = [
    "This is a local Ollama/MLX/CPU comparison on unverified local hardware, "
    "completely separate from the committed A100 3-seed 6-arm benchmark (historical_final/v1).",
    "Outputs are isolated under runs/ (or an explicit safe --out-dir) and never "
    "modify committed benchmark evidence.",
    "Closed-book arms receive no document context; BM25 RAG arms retrieve top-k "
    "source elements locally with zero raw-content cloud egress.",
]


def _is_same_or_inside(target: str, root: str) -> bool:
    return target == root or target.startswith(root + os.sep)


def _assert_safe_out_dir(out_dir: str) -> str:
    """Refuse writes into protected historical benchmark or quantization trees."""
    if not isinstance(out_dir, str) or not out_dir.strip():
        raise ValueError("out_dir must be a non-empty path")

    target = os.path.realpath(os.path.abspath(out_dir))
    forbidden_hist = os.path.realpath(
        os.path.join(_WF_DIR, "benchmarks", "pdf_native", "historical_final")
    )
    forbidden_quant = os.path.realpath(os.path.join(_PKG_ROOT, "quantization"))

    if _is_same_or_inside(target, forbidden_hist):
        raise ValueError(
            "Refusing to write local comparison output inside protected "
            "historical_final benchmark directory."
        )
    if _is_same_or_inside(target, forbidden_quant):
        raise ValueError(
            "Refusing to write local comparison output inside protected "
            "quantization package directory."
        )
    return os.path.abspath(out_dir)


def _default_out_dir(preset_id: str) -> str:
    run_id = new_run_id(preset_id.replace(".", "_"))
    return os.path.join("runs", "local_compare", run_id)


def build_provider_from_preset(
    preset_info: Dict[str, Any],
    *,
    ollama_opener: Optional[Any] = None,
    mlx_runner: Optional[Callable[..., str]] = None,
) -> Any:
    """Gate backend via fail-closed local policy and construct its provider."""
    backend = str(preset_info.get("backend", ""))
    guard_provider_call(
        DocumentPolicy(classification="restricted", raw_content_egress="denied"),
        backend,
    )
    if backend == "ollama":
        return LiveOllamaProvider(
            model=preset_info["model"],
            host=preset_info.get("host"),
            opener=ollama_opener,
        )
    if backend == "mlx":
        return LocalMLXProvider(
            model=preset_info["model"],
            runner=mlx_runner,
        )
    raise ValueError(f"Unsupported local backend {backend!r}")


def build_local_generate_fn(
    provider: Any,
    *,
    system: str = RA.EVAL_SYSTEM,
    max_new_tokens: int = 64,
) -> RA.GenerateFn:
    """Adapt a local provider into the benchmark's ``GenerateFn`` interface."""
    mnt = int(max_new_tokens)

    def _gen(items: List[Dict[str, str]]) -> List[str]:
        return [
            provider.generate_with_context(
                it["question"],
                it.get("context", ""),
                system=system,
                max_new_tokens=mnt,
            )
            for it in items
        ]

    return _gen


def inspect_sft_model_dir(sft_model: str) -> Dict[str, Any]:
    """Inspect a local SFT directory or HF repo reference without importing torch."""
    if os.path.isdir(sft_model):
        return {
            "exists": True,
            "has_config": os.path.isfile(os.path.join(sft_model, "config.json")),
            "has_cook_messages": os.path.isfile(
                os.path.join(sft_model, "_train.messages.jsonl")
            ),
            "path": os.path.basename(os.path.normpath(sft_model)),
        }
    ref = (
        os.path.basename(os.path.normpath(sft_model))
        if os.path.isabs(sft_model)
        else sft_model
    )
    return {
        "exists": False,
        "has_config": False,
        "has_cook_messages": False,
        "reference": ref,
    }


def _build_sft_generate_fn(
    sft_model: Optional[str],
    *,
    max_new_tokens: int,
    sft_generate_fn_override: Optional[RA.GenerateFn] = None,
) -> Optional[RA.GenerateFn]:
    if sft_generate_fn_override is not None:
        return sft_generate_fn_override
    if not sft_model:
        return None
    try:
        model, tok = RA.load_model_and_tok(sft_model)
    except ImportError as exc:
        raise ProviderError(
            'SFT model loading requires optional torch/transformers: '
            f'pip install -e "pdf_qa_extraction[workflow,train]" ({exc})'
        ) from exc
    cfg = RA.make_config(sft_model, smoke=False)
    cfg["eval"]["max_new_tokens"] = int(max_new_tokens)
    cfg["eval"]["batch_size"] = 1
    return RA.model_generate_fn(cfg, model, tok)


def _fmt_metric(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{val:.4f}"
    return "n/m" if val is None else str(val)


def _render_regression_report(summary: Dict[str, Any]) -> str:
    preset = summary["preset"]
    ret = summary["retriever"]
    lines = [
        "# Local Comparison Report — Public Regression Fixture",
        "",
        "> **Local unverified-hardware comparison** (`evidence_tier: "
        f"{summary['evidence_tier']}`, `is_a100_historical_evidence: false`). "
        "Completely separate from the committed A100 3-seed 6-arm benchmark "
        "(`historical_final/v1`).",
        "",
        f"- Preset: `{preset['preset_id']}` (backend=`{preset['backend']}`, "
        f"model=`{preset['model']}`)",
        f"- Examples: `{summary['n_examples']}` · max_new_tokens=`{summary['max_new_tokens']}`",
        f"- Retriever: `{ret['kind']}` k=`{ret['k']}` (docs=`{ret['n_docs']}`, "
        f"hash=`{ret['config_hash'][:12]}`)",
    ]
    if summary.get("sft_model"):
        sft = summary["sft_model"]
        label = sft.get("path") or sft.get("reference") or "sft"
        lines.append(f"- SFT model: `{label}` (local_dir={sft.get('exists')})")

    lines += [
        "",
        "## Arm Metrics",
        "",
        "| Arm | Retrieval | EM | F1 | Cite-Span | Grounded | PII-Leak | Gen (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm_name, arm_info in summary["arms"].items():
        m = arm_info.get("metrics", {})
        lines.append(
            f"| `{arm_name}` | {'ON' if arm_info.get('retrieval') else 'OFF'} | "
            f"{_fmt_metric(m.get('em'))} | {_fmt_metric(m.get('f1'))} | "
            f"{_fmt_metric(m.get('citation_span_accuracy'))} | "
            f"{_fmt_metric(m.get('groundedness_rate'))} | "
            f"{_fmt_metric(m.get('pii_leakage_rate'))} | "
            f"{_fmt_metric(m.get('gen_seconds'))} |"
        )

    lines += ["", "## Paired Bootstrap Comparisons (95% CI)", ""]
    for comp_name, comp in summary.get("comparisons", {}).items():
        f1 = comp.get("f1", {})
        em = comp.get("em", {})
        lines.append(
            f"- **{comp_name}** (`{comp['arms'][0]}` vs `{comp['arms'][1]}`): "
            f"F1 Δ={f1.get('delta')} CI95={f1.get('ci95')} (n={f1.get('n_pairs', 0)}); "
            f"EM Δ={em.get('delta')} CI95={em.get('ci95')}"
        )

    lines += ["", "## Honesty Notes", ""]
    for note in summary.get("honesty_notes", []):
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def _render_pdf_report(summary: Dict[str, Any]) -> str:
    preset = summary["preset"]
    ret = summary["retriever"]
    lines = [
        f"# Local Comparison Report — Custom PDF (`{summary['pdf_name']}`)",
        "",
        "> **Local unverified-hardware comparison** (`evidence_tier: "
        f"{summary['evidence_tier']}`, `is_a100_historical_evidence: false`). "
        "Completely separate from the committed A100 3-seed 6-arm benchmark "
        "(`historical_final/v1`).",
        "",
        f"- PDF: `{summary['pdf_name']}` (sha256=`{summary['pdf_sha256']}`, "
        f"pages=`{summary['n_pages']}`, elements=`{summary['n_elements']}`)",
        f"- Preset: `{preset['preset_id']}` (backend=`{preset['backend']}`, "
        f"model=`{preset['model']}`)",
        f"- Retriever: `{ret['kind']}` k=`{ret['k']}` (docs=`{ret['n_docs']}`, "
        f"hash=`{ret['config_hash'][:12]}`)",
        "",
        "## Side-by-Side Answers",
        "",
    ]
    for idx, row in enumerate(summary.get("results", []), start=1):
        lines.append(f"### Q{idx}: {row['question']}")
        lines.append("")
        for arm_name, answer in row.get("answers", {}).items():
            lines.append(f"- **{arm_name}**: {answer or '(empty)'}")
        cites = row.get("retrieved_citations", [])
        if cites:
            cite_str = ", ".join(
                f"`{c['element_id']}`(p{c['page']}, score={c['score']})"
                if c.get("page") is not None
                else f"`{c['element_id']}`(score={c['score']})"
                for c in cites
            )
            lines.append(f"- **BM25 citations**: {cite_str}")
        lines.append("")

    lines += ["## Honesty Notes", ""]
    for note in summary.get("honesty_notes", []):
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def _write_summary_and_report(
    resolved_out_dir: str,
    summary: Dict[str, Any],
    report_md: str,
) -> None:
    os.makedirs(resolved_out_dir, exist_ok=True)
    with open(
        os.path.join(resolved_out_dir, "local_compare_summary.json"),
        "w",
        encoding="utf-8",
    ) as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    with open(
        os.path.join(resolved_out_dir, "local_compare_report.md"),
        "w",
        encoding="utf-8",
    ) as fh:
        fh.write(report_md)


def compare_on_regression(
    preset_name: str = "ollama-qwen3.5",
    model_override: Optional[str] = None,
    host_override: Optional[str] = None,
    sft_model: Optional[str] = None,
    out_dir: Optional[str] = None,
    limit: Optional[int] = None,
    max_new_tokens: int = 64,
    dry_run: bool = False,
    provider_override: Optional[Any] = None,
    sft_generate_fn_override: Optional[RA.GenerateFn] = None,
) -> Dict[str, Any]:
    """Compare closed-book vs BM25 RAG (and optional local SFT) on regression rows."""
    preset_info = resolve_local_preset(
        preset_name,
        model_override=model_override,
        host_override=host_override,
    )
    if limit is not None and int(limit) <= 0:
        raise ValueError("limit must be a positive integer")

    resolved_out_dir = _assert_safe_out_dir(
        out_dir if out_dir is not None else _default_out_dir(preset_info["preset_id"])
    )

    eval_rows = RA.load_eval_rows()
    if limit is not None:
        eval_rows = eval_rows[: int(limit)]
    if not eval_rows:
        raise ValueError("No evaluation rows available for local comparison")

    corpus = RA.build_eval_corpus(eval_rows)
    index = BM25Index.build(corpus)
    retriever = Retriever(index)
    corpus_by_id = {c["element_id"]: c for c in corpus}
    pii_terms = RA.load_pii_terms()

    has_sft = bool(sft_model or sft_generate_fn_override)
    arms_planned = ["local_closed_book", "local_bm25_rag"] + (
        ["local_sft_closed_book", "local_sft_bm25_rag"] if has_sft else []
    )

    if dry_run:
        hits = retriever.search(eval_rows[0]["question"], RA.RETRIEVAL_K)
        return {
            "run_kind": "local_comparison",
            "evidence_tier": "dry_run",
            "is_a100_historical_evidence": False,
            "mode": "regression",
            "preset": preset_info,
            "n_examples": len(eval_rows),
            "retriever": {
                "kind": "bm25",
                "k": RA.RETRIEVAL_K,
                "n_docs": len(index),
                "config_hash": index.config_hash,
            },
            "arms_planned": arms_planned,
            "sft_model": inspect_sft_model_dir(sft_model) if sft_model else None,
            "sample_question": eval_rows[0]["question"],
            "sample_bm25_hits": [
                {"element_id": h.element_id, "score": round(h.score, 4)}
                for h in hits
            ],
            "honesty_notes": list(_HONESTY_NOTES),
        }

    per_ex_dir = os.path.join(resolved_out_dir, "per_example")
    os.makedirs(per_ex_dir, exist_ok=True)

    provider = provider_override or build_provider_from_preset(preset_info)
    base_gfn = build_local_generate_fn(provider, max_new_tokens=max_new_tokens)

    arms_summary: Dict[str, Any] = {}
    per_example_by_arm: Dict[str, List[Dict[str, Any]]] = {}

    def _run_arm(arm_name: str, gfn: RA.GenerateFn, use_retrieval: bool) -> None:
        gen = RA.generate_predictions(
            eval_rows,
            gfn,
            retriever=retriever if use_retrieval else None,
            corpus_by_id=corpus_by_id,
            k=RA.RETRIEVAL_K,
        )
        scored = RA.score_arm(
            eval_rows,
            gen,
            pii_terms=pii_terms,
            k=RA.RETRIEVAL_K,
        )
        records = scored["per_example"]
        per_example_by_arm[arm_name] = records
        arm_path = os.path.join(per_ex_dir, f"{arm_name}.jsonl")
        with open(arm_path, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        agg = dict(scored["aggregate"])
        agg["gen_seconds"] = gen["gen_seconds"]
        arms_summary[arm_name] = {
            "status": "measured",
            "retrieval": use_retrieval,
            "metrics": agg,
            "per_example_file": f"per_example/{arm_name}.jsonl",
        }

    _run_arm("local_closed_book", base_gfn, False)
    _run_arm("local_bm25_rag", base_gfn, True)

    if has_sft:
        sft_gfn = _build_sft_generate_fn(
            sft_model,
            max_new_tokens=max_new_tokens,
            sft_generate_fn_override=sft_generate_fn_override,
        )
        assert sft_gfn is not None
        _run_arm("local_sft_closed_book", sft_gfn, False)
        _run_arm("local_sft_bm25_rag", sft_gfn, True)

    comparisons: Dict[str, Any] = {
        "rag_vs_closed_book": {
            "arms": ["local_bm25_rag", "local_closed_book"],
            "f1": RA.paired_bootstrap_delta(
                per_example_by_arm["local_bm25_rag"],
                per_example_by_arm["local_closed_book"],
                "f1",
            ),
            "em": RA.paired_bootstrap_delta(
                per_example_by_arm["local_bm25_rag"],
                per_example_by_arm["local_closed_book"],
                "em",
            ),
        }
    }
    if has_sft:
        comparisons["sft_rag_vs_base_rag"] = {
            "arms": ["local_sft_bm25_rag", "local_bm25_rag"],
            "f1": RA.paired_bootstrap_delta(
                per_example_by_arm["local_sft_bm25_rag"],
                per_example_by_arm["local_bm25_rag"],
                "f1",
            ),
            "em": RA.paired_bootstrap_delta(
                per_example_by_arm["local_sft_bm25_rag"],
                per_example_by_arm["local_bm25_rag"],
                "em",
            ),
        }
        comparisons["sft_vs_base_closed_book"] = {
            "arms": ["local_sft_closed_book", "local_closed_book"],
            "f1": RA.paired_bootstrap_delta(
                per_example_by_arm["local_sft_closed_book"],
                per_example_by_arm["local_closed_book"],
                "f1",
            ),
            "em": RA.paired_bootstrap_delta(
                per_example_by_arm["local_sft_closed_book"],
                per_example_by_arm["local_closed_book"],
                "em",
            ),
        }

    summary: Dict[str, Any] = {
        "run_kind": "local_comparison",
        "evidence_tier": "local_unverified_hardware",
        "is_a100_historical_evidence": False,
        "mode": "regression",
        "run_id": os.path.basename(os.path.normpath(resolved_out_dir)),
        "preset": preset_info,
        "n_examples": len(eval_rows),
        "max_new_tokens": int(max_new_tokens),
        "retriever": {
            "kind": "bm25",
            "k": RA.RETRIEVAL_K,
            "n_docs": len(index),
            "config_hash": index.config_hash,
        },
        "sft_model": inspect_sft_model_dir(sft_model) if sft_model else None,
        "arms": arms_summary,
        "comparisons": comparisons,
        "honesty_notes": list(_HONESTY_NOTES),
    }

    report_md = _render_regression_report(summary)
    _write_summary_and_report(resolved_out_dir, summary, report_md)
    return summary


def compare_on_pdf(
    pdf_path: str,
    questions: Sequence[str],
    preset_name: str = "ollama-qwen3.5",
    model_override: Optional[str] = None,
    host_override: Optional[str] = None,
    sft_model: Optional[str] = None,
    out_dir: Optional[str] = None,
    max_new_tokens: int = 64,
    dry_run: bool = False,
    provider_override: Optional[Any] = None,
    sft_generate_fn_override: Optional[RA.GenerateFn] = None,
) -> Dict[str, Any]:
    """Compare closed-book vs BM25 RAG (and optional local SFT) on a custom PDF."""
    preset_info = resolve_local_preset(
        preset_name,
        model_override=model_override,
        host_override=host_override,
    )
    q_list = [
        q.strip()
        for q in (questions or [])
        if isinstance(q, str) and q.strip()
    ]
    if not q_list:
        raise ValueError(
            "At least one non-empty question (-q/--question) is required for --pdf comparison"
        )

    resolved_out_dir = _assert_safe_out_dir(
        out_dir if out_dir is not None else _default_out_dir(preset_info["preset_id"])
    )

    inspect_pdf(pdf_path)
    doc = parse_pdf(pdf_path)

    corpus = [
        {"element_id": e.element_id, "text": e.text, "page": e.page}
        for e in doc.elements
        if getattr(e, "text", "").strip()
    ]
    corpus_by_id = {c["element_id"]: c for c in corpus}
    index = BM25Index.build(corpus)
    retriever = Retriever(index)

    has_sft = bool(sft_model or sft_generate_fn_override)
    arms_planned = ["local_closed_book", "local_bm25_rag"] + (
        ["local_sft_closed_book", "local_sft_bm25_rag"] if has_sft else []
    )

    if dry_run:
        hits = retriever.search(q_list[0], RA.RETRIEVAL_K)
        return {
            "run_kind": "local_comparison",
            "evidence_tier": "dry_run",
            "is_a100_historical_evidence": False,
            "mode": "custom_pdf",
            "pdf_name": os.path.basename(pdf_path),
            "pdf_sha256": doc.sha256[:16],
            "n_pages": doc.n_pages,
            "n_elements": len(corpus),
            "questions": q_list,
            "retriever": {
                "kind": "bm25",
                "k": RA.RETRIEVAL_K,
                "n_docs": len(index),
                "config_hash": index.config_hash,
            },
            "arms_planned": arms_planned,
            "sample_bm25_hits": [
                {"element_id": h.element_id, "score": round(h.score, 4)}
                for h in hits
            ],
            "preset": preset_info,
            "sft_model": inspect_sft_model_dir(sft_model) if sft_model else None,
            "honesty_notes": list(_HONESTY_NOTES),
        }

    from quantization.v2_pipeline import extract_answer

    provider = provider_override or build_provider_from_preset(preset_info)
    base_gfn = build_local_generate_fn(provider, max_new_tokens=max_new_tokens)
    sft_gfn = (
        _build_sft_generate_fn(
            sft_model,
            max_new_tokens=max_new_tokens,
            sft_generate_fn_override=sft_generate_fn_override,
        )
        if has_sft
        else None
    )

    closed_items: List[Dict[str, str]] = []
    rag_items: List[Dict[str, str]] = []
    citations_per_q: List[List[Dict[str, Any]]] = []

    for q in q_list:
        hits = retriever.search(q, RA.RETRIEVAL_K)
        parts: List[str] = []
        cites: List[Dict[str, Any]] = []
        for h in hits:
            el = corpus_by_id.get(h.element_id, {})
            txt = el.get("text", "")
            parts.append(txt)
            cites.append(
                {
                    "element_id": h.element_id,
                    "page": el.get("page"),
                    "score": round(h.score, 4),
                    "quote": txt[:240],
                }
            )
        ctx = "\n".join(f"- {p}" for p in parts)
        closed_items.append({"question": q, "context": ""})
        rag_items.append({"question": q, "context": ctx})
        citations_per_q.append(cites)

    arms_summary: Dict[str, Any] = {}
    arm_answers: Dict[str, List[str]] = {}

    def _run_pdf_arm(arm_name: str, gfn: RA.GenerateFn, items: List[Dict[str, str]], use_retrieval: bool) -> None:
        t0 = time.time()
        raws = gfn(items)
        dt = round(time.time() - t0, 2)
        extracted = [extract_answer(r or "") for r in raws]
        arm_answers[arm_name] = extracted
        arms_summary[arm_name] = {
            "status": "measured",
            "retrieval": use_retrieval,
            "n_questions": len(items),
            "gen_seconds": dt,
        }

    _run_pdf_arm("local_closed_book", base_gfn, closed_items, False)
    _run_pdf_arm("local_bm25_rag", base_gfn, rag_items, True)
    if sft_gfn is not None:
        _run_pdf_arm("local_sft_closed_book", sft_gfn, closed_items, False)
        _run_pdf_arm("local_sft_bm25_rag", sft_gfn, rag_items, True)

    results: List[Dict[str, Any]] = []
    for i, q in enumerate(q_list):
        results.append(
            {
                "question": q,
                "retrieved_citations": citations_per_q[i],
                "answers": {arm: vals[i] for arm, vals in arm_answers.items()},
            }
        )

    summary: Dict[str, Any] = {
        "run_kind": "local_comparison",
        "evidence_tier": "local_unverified_hardware",
        "is_a100_historical_evidence": False,
        "mode": "custom_pdf",
        "run_id": os.path.basename(os.path.normpath(resolved_out_dir)),
        "pdf_name": os.path.basename(pdf_path),
        "pdf_sha256": doc.sha256[:16],
        "n_pages": doc.n_pages,
        "n_elements": len(corpus),
        "max_new_tokens": int(max_new_tokens),
        "preset": preset_info,
        "retriever": {
            "kind": "bm25",
            "k": RA.RETRIEVAL_K,
            "n_docs": len(index),
            "config_hash": index.config_hash,
        },
        "sft_model": inspect_sft_model_dir(sft_model) if sft_model else None,
        "arms": arms_summary,
        "results": results,
        "honesty_notes": list(_HONESTY_NOTES),
    }

    report_md = _render_pdf_report(summary)
    _write_summary_and_report(resolved_out_dir, summary, report_md)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="pdf2llm local-compare",
        description=(
            "로컬 Ollama/MLX 프리셋으로 closed-book vs BM25 RAG vs SFT 비교 "
            "(A100 커밋 벤치마크와 분리된 로컬 실행)"
        ),
    )
    ap.add_argument(
        "--preset",
        default="ollama-qwen3.5",
        help="로컬 프리셋 (기본 ollama-qwen3.5)",
    )
    ap.add_argument(
        "--list-presets",
        dest="list_presets",
        action="store_true",
        help="사용 가능한 Ollama/MLX 로컬 프리셋 목록 출력",
    )
    ap.add_argument("--model", default=None, help="프리셋 모델 태그 오버라이드")
    ap.add_argument(
        "--host",
        default=None,
        help="Ollama 루프백 URL (예: http://127.0.0.1:11434; 비루프백 차단)",
    )
    ap.add_argument(
        "--sft-model",
        dest="sft_model",
        default=None,
        help="비교할 로컬 SFT 모델 디렉터리(예: runs/cook_demo) 또는 HF repo id",
    )
    ap.add_argument("--pdf", default=None, help="비교할 PDF 파일 경로")
    ap.add_argument(
        "-q",
        "--question",
        action="append",
        default=None,
        help="--pdf 시 비교할 질문 (여러 번 지정 가능)",
    )
    ap.add_argument(
        "--out-dir",
        dest="out_dir",
        default=None,
        help="결과 출력 디렉터리 (기본 runs/local_compare/<run_id>)",
    )
    ap.add_argument("--limit", type=int, default=None, help="회귀셋 평가 문항 수 상한")
    ap.add_argument(
        "--max-new-tokens",
        dest="max_new_tokens",
        type=int,
        default=64,
        help="생성 토큰 상한 (기본 64)",
    )
    ap.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="추론 없이 프리셋·BM25 검색·구성을 오프라인 검증",
    )
    args = ap.parse_args(argv)

    if args.list_presets:
        print(format_presets_table())
        return 0

    setup_hint = ""
    try:
        preset_info = resolve_local_preset(
            args.preset,
            model_override=args.model,
            host_override=args.host,
        )
        setup_hint = str(preset_info.get("setup_hint", ""))
        chosen_out_dir = args.out_dir or _default_out_dir(preset_info["preset_id"])

        if args.pdf:
            result = compare_on_pdf(
                args.pdf,
                args.question or [],
                preset_name=args.preset,
                model_override=args.model,
                host_override=args.host,
                sft_model=args.sft_model,
                out_dir=chosen_out_dir,
                max_new_tokens=args.max_new_tokens,
                dry_run=args.dry_run,
            )
        else:
            result = compare_on_regression(
                preset_name=args.preset,
                model_override=args.model,
                host_override=args.host,
                sft_model=args.sft_model,
                out_dir=chosen_out_dir,
                limit=args.limit,
                max_new_tokens=args.max_new_tokens,
                dry_run=args.dry_run,
            )
    except (LoopbackOnlyError, ValueError) as exc:
        print(f"[local-compare] 설정/보안 오류: {exc}", file=sys.stderr)
        return 2
    except (ProviderError, OSError, PDFQuarantined) as exc:
        print(f"[local-compare] 실행 실패: {exc}", file=sys.stderr)
        if setup_hint:
            print(f"  → 로컬 백엔드 준비: {setup_hint}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print(
        f"[local-compare] 완료 — preset={result['preset']['preset_id']} "
        f"({result['preset']['backend']}:{result['preset']['model']}) · "
        f"evidence_tier={result['evidence_tier']}"
    )
    if result["mode"] == "regression":
        for arm_name, info in result["arms"].items():
            m = info["metrics"]
            print(
                f"  - {arm_name:24} EM={_fmt_metric(m.get('em'))} "
                f"F1={_fmt_metric(m.get('f1'))} ({_fmt_metric(m.get('gen_seconds'))}s)"
            )
        delta = result["comparisons"]["rag_vs_closed_book"]["f1"]
        print(
            f"  Δ(BM25 RAG vs closed-book) F1={delta.get('delta')} CI95={delta.get('ci95')}"
        )
    else:
        for idx, row in enumerate(result["results"], start=1):
            print(f"  Q{idx}: {row['question']}")
            for arm_name, ans in row["answers"].items():
                print(f"    - {arm_name:24}: {ans or '(빈 응답)'}")

    print(
        f"  산출물: {os.path.join(chosen_out_dir, 'local_compare_summary.json')} / "
        f"{os.path.join(chosen_out_dir, 'local_compare_report.md')}"
    )
    print(
        "  (참고: 로컬 비교 결과는 A100 3-seed 6-arm historical_final/v1 벤치마크와 별개입니다.)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
