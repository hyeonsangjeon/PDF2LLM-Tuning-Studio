"""Tests for local Ollama/MLX presets, loopback SSRF guard, policy gate, and CLI flags.

scan-secrets: allow-file (this test file deliberately passes private, internal,
and cloud-metadata IP/host fixtures to verify fail-closed SSRF rejection).

All tests are pure CPU and completely offline: no network calls, no running
Ollama daemon, and no torch/mlx dependencies are required.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys

_HERE = os.path.dirname(__file__)
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pytest  # noqa: E402

from pdf_qa.cli import build_parser  # noqa: E402
from pdf_qa.local_presets import (  # noqa: E402
    LOCAL_PRESETS,
    LocalPreset,
    LoopbackOnlyError,
    format_presets_table,
    get_preset,
    list_presets,
    resolve_local_preset,
    validate_loopback_url,
)
from pdf_qa.policy import (  # noqa: E402
    DocumentPolicy,
    EgressBlocked,
    egress_decision,
    guard_provider_call,
)


def _loopback_addrinfo(host, port, *args, **kwargs):
    assert host == "localhost"
    return [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 0, 0, 0)),
    ]


# --------------------------------------------------------------------------- #
# 1. Preset registry & resolution                                             #
# --------------------------------------------------------------------------- #
def test_list_presets_contains_all_four_canonical_presets():
    presets = list_presets()
    assert len(presets) == 4
    assert all(isinstance(p, LocalPreset) for p in presets)

    by_id = {p.id: p for p in presets}
    assert list(by_id.keys()) == [
        "ollama-qwen3.5",
        "ollama-gemma4",
        "mlx-qwen3.5",
        "mlx-gemma4",
    ]

    expected = {
        "ollama-qwen3.5": ("ollama", "Qwen3.5", "http://127.0.0.1:11434"),
        "ollama-gemma4": ("ollama", "Gemma 4", "http://127.0.0.1:11434"),
        "mlx-qwen3.5": ("mlx", "Qwen3.5", None),
        "mlx-gemma4": ("mlx", "Gemma 4", None),
    }
    for preset_id, (backend, family, default_host) in expected.items():
        preset = by_id[preset_id]
        assert preset.backend == backend
        assert preset.family == family
        assert preset.default_host == default_host
        assert preset.model
        assert preset.setup_hint


@pytest.mark.parametrize(
    ("alias", "expected_id"),
    [
        ("ollama-qwen3.5", "ollama-qwen3.5"),
        ("ollama-qwen35", "ollama-qwen3.5"),
        ("mlx-qwen35", "mlx-qwen3.5"),
        ("qwen3.5-ollama", "ollama-qwen3.5"),
        ("gemma4-ollama", "ollama-gemma4"),
        ("qwen3.5-mlx", "mlx-qwen3.5"),
        ("gemma4-mlx", "mlx-gemma4"),
        ("OLLAMA_QWEN3.5", "ollama-qwen3.5"),
        ("OLLAMA_QWEN35", "ollama-qwen3.5"),
        ("  MLX_QWEN35  ", "mlx-qwen3.5"),
        ("MLX_GEMMA4", "mlx-gemma4"),
        ("Ollama_Gemma4", "ollama-gemma4"),
    ],
)
def test_get_preset_handles_aliases_and_normalization(alias, expected_id):
    preset = get_preset(alias)
    assert preset.id == expected_id
    assert preset == LOCAL_PRESETS[expected_id]


@pytest.mark.parametrize("bad_name", ["", "   ", "unknown-preset", "vllm-qwen3.5", None])
def test_get_preset_rejects_unknown_id(bad_name):
    with pytest.raises(ValueError) as exc:
        get_preset(bad_name)  # type: ignore[arg-type]
    msg = str(exc.value)
    for preset_id in LOCAL_PRESETS:
        assert preset_id in msg


def test_resolve_local_preset_ollama_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    resolved = resolve_local_preset("ollama-qwen3.5")
    assert resolved["preset_id"] == "ollama-qwen3.5"
    assert resolved["backend"] == "ollama"
    assert resolved["family"] == "Qwen3.5"
    assert resolved["model"] == LOCAL_PRESETS["ollama-qwen3.5"].model
    assert resolved["host"] == "http://127.0.0.1:11434"

    overridden = resolve_local_preset(
        "ollama-qwen35",
        model_override="  qwen3.5:14b  ",
        host_override="127.0.0.2:11435/",
    )
    assert overridden["preset_id"] == "ollama-qwen3.5"
    assert overridden["model"] == "qwen3.5:14b"
    assert overridden["host"] == "http://127.0.0.2:11435"


def test_resolve_local_preset_uses_ollama_host_env_fallback(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.3:11434/")
    resolved = resolve_local_preset("ollama-gemma4")
    assert resolved["host"] == "http://127.0.0.3:11434"

    # Explicit host_override takes precedence over OLLAMA_HOST.
    explicit = resolve_local_preset("ollama-gemma4", host_override="http://[::1]:11434/")
    assert explicit["host"] == "http://[::1]:11434"


def test_resolve_local_preset_rejects_non_loopback_ollama_host_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://169.254.169.254:11434")
    with pytest.raises(LoopbackOnlyError):
        resolve_local_preset("ollama-qwen3.5")

    monkeypatch.setenv("OLLAMA_HOST", "http://10.0.0.5:11434")
    with pytest.raises(LoopbackOnlyError):
        resolve_local_preset("ollama-gemma4")


def test_resolve_local_preset_mlx_allows_model_override_and_rejects_host(monkeypatch):
    # Even if OLLAMA_HOST is set in the environment, MLX presets ignore it and return host=None.
    monkeypatch.setenv("OLLAMA_HOST", "http://169.254.169.254:11434")

    resolved = resolve_local_preset("mlx-gemma4", model_override="mlx-community/custom-4bit")
    assert resolved["preset_id"] == "mlx-gemma4"
    assert resolved["backend"] == "mlx"
    assert resolved["family"] == "Gemma 4"
    assert resolved["model"] == "mlx-community/custom-4bit"
    assert resolved["host"] is None

    with pytest.raises(ValueError, match="--host"):
        resolve_local_preset("mlx-qwen3.5", host_override="http://127.0.0.1:11434")


def test_format_presets_table_includes_all_presets_and_setup_hints():
    table = format_presets_table()
    for preset in list_presets():
        assert preset.id in table
        assert preset.backend in table
        assert preset.family in table
        assert preset.model in table
        assert preset.setup_hint in table


# --------------------------------------------------------------------------- #
# 2. Loopback SSRF guard (validate_loopback_url)                              #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("https://127.0.0.1:11434/", "https://127.0.0.1:11434"),
        ("http://127.0.0.2:11434", "http://127.0.0.2:11434"),
        ("http://[::1]:11434", "http://[::1]:11434"),
        ("127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("[::1]:11434", "http://[::1]:11434"),
    ],
)
def test_validate_loopback_url_allows_literal_loopback_without_dns(monkeypatch, raw_url, expected):
    def _forbid_dns(*args, **kwargs):
        raise AssertionError(f"socket.getaddrinfo must not be called for literal IP {raw_url!r}")

    monkeypatch.setattr(socket, "getaddrinfo", _forbid_dns)
    assert validate_loopback_url(raw_url) == expected


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("http://localhost:11434", "http://localhost:11434"),
        ("http://localhost:11434/", "http://localhost:11434"),
        ("localhost:11434", "http://localhost:11434"),
    ],
)
def test_validate_loopback_url_allows_verified_localhost(monkeypatch, raw_url, expected):
    monkeypatch.setattr(socket, "getaddrinfo", _loopback_addrinfo)
    assert validate_loopback_url(raw_url) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        # Cloud metadata IP
        "http://169.254.169.254/latest/meta-data/",
        # RFC1918 private IPs
        "http://10.0.0.1:11434",
        "http://192.168.1.10:11434",
        "http://172.16.0.5:11434",
        # Wildcard / unspecified
        "http://0.0.0.0:11434",
        "http://[::]:11434",
        # IPv6 link-local, IPv4-mapped non-loopback, and zone IDs
        "http://[fe80::1]:11434",
        "http://[::ffff:169.254.169.254]:11434",
        "http://[::1%25lo0]:11434",
        # Embedded credentials / authority confusion
        "http://user:pass@127.0.0.1:11434",
        "http://127.0.0.1@169.254.169.254:11434",
        # Dangerous schemes
        "file:///etc/passwd",
        "ftp://127.0.0.1:11434",
        "gopher://127.0.0.1:11434",
        # Query / fragment / control chars / whitespace / backslash / invalid port / empty
        "http://127.0.0.1:11434?x=1",
        "http://127.0.0.1:11434#frag",
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        "http://127.0.0.1:",
        "http://127.0.0.1:11434\r\nX: y",
        "http://127.0.0.1:11434/a b",
        "http://127.0.0.1:11434\\@169.254.169.254",
        "",
        "   ",
    ],
)
def test_validate_loopback_url_rejects_ssrf_and_malformed_urls(monkeypatch, bad_url):
    def _forbid_dns(*args, **kwargs):
        raise AssertionError(f"socket.getaddrinfo must not be called for {bad_url!r}")

    monkeypatch.setattr(socket, "getaddrinfo", _forbid_dns)
    assert issubclass(LoopbackOnlyError, ValueError)
    with pytest.raises(LoopbackOnlyError):
        validate_loopback_url(bad_url)


@pytest.mark.parametrize(
    "domain_url",
    [
        "http://example.com:11434",
        "http://ollama.internal:11434",
        "http://169.254.169.254.nip.io:11434",
    ],
)
def test_validate_loopback_url_rejects_domains_without_calling_getaddrinfo(monkeypatch, domain_url):
    calls = []

    def _spy_getaddrinfo(*args, **kwargs):
        calls.append((args, kwargs))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", _spy_getaddrinfo)
    with pytest.raises(LoopbackOnlyError):
        validate_loopback_url(domain_url)
    assert calls == [], f"Non-localhost domain triggered DNS lookup: {calls}"


def test_validate_loopback_url_rejects_dns_rebinding_poisoned_localhost(monkeypatch):
    def _poisoned_localhost(host, port, *args, **kwargs):
        assert host == "localhost"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", _poisoned_localhost)
    with pytest.raises(LoopbackOnlyError):
        validate_loopback_url("http://localhost:11434")


def test_validate_loopback_url_rejects_mixed_poisoned_and_failed_localhost_dns(monkeypatch):
    def _mixed_localhost(host, port, *args, **kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 0)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", _mixed_localhost)
    with pytest.raises(LoopbackOnlyError):
        validate_loopback_url("http://localhost:11434")

    def _dns_error(host, port, *args, **kwargs):
        raise socket.gaierror("offline resolution failure")

    monkeypatch.setattr(socket, "getaddrinfo", _dns_error)
    with pytest.raises(LoopbackOnlyError):
        validate_loopback_url("http://localhost:11434")


def test_validate_loopback_url_rejects_non_string():
    with pytest.raises(LoopbackOnlyError):
        validate_loopback_url(None)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# 3. Policy gate (pdf_qa.policy)                                              #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("provider", ["mlx", "local_mlx", "local_ollama", "ollama"])
def test_policy_permits_local_ollama_and_mlx_under_restricted(provider):
    restricted = DocumentPolicy(classification="restricted", raw_content_egress="denied")
    allowed, reason = egress_decision(restricted, provider)
    assert allowed is True
    assert "local" in reason.lower()
    guard_provider_call(restricted, provider)


@pytest.mark.parametrize("provider", ["azure", "openai", "bedrock"])
def test_policy_blocks_cloud_providers_under_restricted(provider):
    restricted = DocumentPolicy(classification="restricted", raw_content_egress="denied")
    allowed, _ = egress_decision(restricted, provider)
    assert allowed is False
    with pytest.raises(EgressBlocked):
        guard_provider_call(restricted, provider)


# --------------------------------------------------------------------------- #
# 4. CLI parser (pdf_qa.cli.build_parser)                                     #
# --------------------------------------------------------------------------- #
def test_cli_ask_preset_compare_rag_preserves_none_model():
    parser = build_parser()
    args = parser.parse_args(
        [
            "ask",
            "--preset",
            "ollama-qwen3.5",
            "--compare-rag",
            "--host",
            "http://127.0.0.1:11434",
            "-q",
            "매출",
        ]
    )
    assert args.command == "ask"
    assert args.preset == "ollama-qwen3.5"
    assert args.compare_rag is True
    assert args.host == "http://127.0.0.1:11434"
    assert args.question == "매출"
    assert args.model is None
    assert args.list_presets is False


def test_cli_ask_list_presets():
    parser = build_parser()
    args = parser.parse_args(["ask", "--list-presets"])
    assert args.command == "ask"
    assert args.list_presets is True
    assert args.model is None


def test_cli_local_compare_flags():
    parser = build_parser()
    args = parser.parse_args(
        [
            "local-compare",
            "--preset",
            "mlx-gemma4",
            "--sft-model",
            "runs/cook_demo",
            "--pdf",
            "sample.pdf",
            "-q",
            "매출",
            "-q",
            "이익",
            "--limit",
            "4",
            "--dry-run",
        ]
    )
    assert args.command == "local-compare"
    assert args.preset == "mlx-gemma4"
    assert args.sft_model == "runs/cook_demo"
    assert args.pdf == "sample.pdf"
    assert args.question == ["매출", "이익"]
    assert args.limit == 4
    assert args.dry_run is True
    assert args.model is None
    assert args.host is None
    assert args.list_presets is False


# --------------------------------------------------------------------------- #
# 5. Zero-heavy-import check                                                  #
# --------------------------------------------------------------------------- #
def test_local_presets_import_pulls_no_heavy_or_workflow_modules():
    probe = (
        "import json, sys; "
        "import pdf_qa.local_presets; "
        "forbidden = ('workflows', 'torch', 'mlx', 'mlx_lm'); "
        "loaded = sorted(m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)); "
        "print(json.dumps(loaded))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = _ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "[]", f"Forbidden modules imported: {proc.stdout}"
