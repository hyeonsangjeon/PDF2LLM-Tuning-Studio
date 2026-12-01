"""Local Ollama / Apple Silicon MLX inference presets and loopback SSRF guard.

This module uses Python's standard library only so core ``pdf_qa`` stays
lightweight and free of ML runtime dependencies (torch, mlx, requests, httpx).
All local Ollama endpoints are validated fail-closed to loopback hosts only.
"""
from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import os
import re
import socket
from typing import Any, Dict, List, Optional
import urllib.parse

_BARE_LOOPBACK_RE = re.compile(
    r"^(localhost|127\.\d{1,3}\.\d{1,3}\.\d{1,3}|\[::1\])(:\d+)?(/.*)?$",
    re.IGNORECASE,
)


class LoopbackOnlyError(ValueError):
    """Raised when a local Ollama endpoint URL fails loopback SSRF validation."""


def validate_loopback_url(url: str) -> str:
    """Validate and normalize a local Ollama endpoint URL (fail-closed SSRF guard).

    Only ``http`` and ``https`` URLs targeting a verified loopback host
    (``localhost`` resolving exclusively to loopback addresses, an IPv4
    loopback address in ``127.0.0.0/8``, or IPv6 ``[::1]``) are permitted.
    """
    if not isinstance(url, str):
        raise LoopbackOnlyError("Ollama host URL must be a string")

    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch in "\x85\u2028\u2029" for ch in url):
        raise LoopbackOnlyError("Ollama host URL must not contain control characters or newlines")

    raw = url.strip()
    if not raw:
        raise LoopbackOnlyError("Ollama host URL must not be empty")
    if any(ch.isspace() for ch in raw):
        raise LoopbackOnlyError("Ollama host URL must not contain whitespace")
    if "\\" in raw:
        raise LoopbackOnlyError("Ollama host URL must not contain backslashes")

    candidate = f"http://{raw}" if _BARE_LOOPBACK_RE.match(raw) else raw

    try:
        parsed = urllib.parse.urlsplit(candidate)
    except ValueError as exc:
        raise LoopbackOnlyError(f"Malformed Ollama host URL: {exc}") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise LoopbackOnlyError(
            f"Unsupported URL scheme {parsed.scheme!r}; only http and https are allowed"
        )

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise LoopbackOnlyError("Embedded credentials are not permitted in local Ollama URLs")

    if parsed.query or "?" in candidate:
        raise LoopbackOnlyError("Query strings are not permitted in local Ollama URLs")
    if parsed.fragment or "#" in candidate:
        raise LoopbackOnlyError("URL fragments are not permitted in local Ollama URLs")

    if parsed.netloc.endswith(":"):
        raise LoopbackOnlyError("Empty port is not permitted in local Ollama URLs")
    try:
        port = parsed.port
    except ValueError as exc:
        raise LoopbackOnlyError(f"Invalid port in local Ollama URL: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise LoopbackOnlyError(f"Port {port} is out of valid range 1..65535")

    host = parsed.hostname
    if not host:
        raise LoopbackOnlyError("Ollama host URL is missing a hostname")
    if "[" in parsed.netloc and ":" not in host:
        raise LoopbackOnlyError(f"Invalid bracketed hostname {host!r} in local Ollama URL")

    host_lower = host.lower()
    if host_lower == "localhost":
        # Case A: resolve localhost and confirm every returned IP is loopback.
        try:
            infos = socket.getaddrinfo("localhost", None, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise LoopbackOnlyError(
                f"Failed to resolve 'localhost' for loopback verification: {exc}"
            ) from exc
        if not infos:
            raise LoopbackOnlyError("'localhost' resolved to no addresses")
        for info in infos:
            sockaddr = info[4]
            addr = str(sockaddr[0]) if sockaddr else ""
            try:
                resolved_ip = ipaddress.ip_address(addr.split("%")[0])
            except ValueError as exc:
                raise LoopbackOnlyError(
                    f"'localhost' resolved to invalid IP address {addr!r}"
                ) from exc
            ipv4_mapped = getattr(resolved_ip, "ipv4_mapped", None)
            is_ok = resolved_ip.is_loopback or (
                ipv4_mapped is not None and ipv4_mapped.is_loopback
            )
            if not is_ok:
                raise LoopbackOnlyError(
                    f"'localhost' resolved to non-loopback address {addr!r}"
                )
    else:
        # Case B: literal IP check (reject zone IDs); Case C: reject non-IP hostnames without DNS.
        if "%" in host:
            raise LoopbackOnlyError(
                f"Zone identifiers are not permitted in local Ollama URL host: {host!r}"
            )
        try:
            ip = ipaddress.ip_address(host.split("%")[0])
        except ValueError as exc:
            raise LoopbackOnlyError(
                f"Non-loopback host {host!r} is forbidden; only loopback hosts "
                "(localhost, 127.0.0.0/8, [::1]) are allowed"
            ) from exc
        if not ip.is_loopback:
            raise LoopbackOnlyError(
                f"IP address {host!r} is not a loopback address; refusing non-loopback endpoint"
            )

    host_part = f"[{host_lower}]" if ":" in host_lower else host_lower
    netloc = f"{host_part}:{port}" if port is not None else host_part
    path = parsed.path.rstrip("/")
    return f"{scheme}://{netloc}{path}"


@dataclass(frozen=True)
class LocalPreset:
    """Canonical specification for a local Ollama or Apple Silicon MLX preset."""

    id: str
    backend: str
    model: str
    family: str
    default_host: Optional[str]
    platform_note: str
    setup_hint: str
    description: str


LOCAL_PRESETS: Dict[str, LocalPreset] = {
    "ollama-qwen3.5": LocalPreset(
        id="ollama-qwen3.5",
        backend="ollama",
        model="qwen3.5:9b",
        family="Qwen3.5",
        default_host="http://127.0.0.1:11434",
        platform_note="Local Ollama daemon (loopback-only, CPU/GPU/Apple Silicon)",
        setup_hint="ollama serve && ollama pull qwen3.5:9b",
        description="Qwen3.5 9B via local Ollama — PDF BM25 RAG vs SFT comparison",
    ),
    "ollama-gemma4": LocalPreset(
        id="ollama-gemma4",
        backend="ollama",
        model="gemma4:e4b",
        family="Gemma 4",
        default_host="http://127.0.0.1:11434",
        platform_note="Local Ollama daemon (loopback-only, CPU/GPU/Apple Silicon)",
        setup_hint="ollama serve && ollama pull gemma4:e4b",
        description="Gemma 4 E4B via local Ollama — lightweight local PDF RAG vs SFT comparison",
    ),
    "mlx-qwen3.5": LocalPreset(
        id="mlx-qwen3.5",
        backend="mlx",
        model="mlx-community/Qwen3.5-4B-Instruct-4bit",
        family="Qwen3.5",
        default_host=None,
        platform_note="Apple Silicon macOS (arm64, optional mlx-lm extra)",
        setup_hint='pip install -e "pdf_qa_extraction[mlx]"',
        description="Qwen3.5 4B 4-bit via Apple Silicon MLX (on-device unified memory)",
    ),
    "mlx-gemma4": LocalPreset(
        id="mlx-gemma4",
        backend="mlx",
        model="mlx-community/gemma-4-e4b-it-4bit",
        family="Gemma 4",
        default_host=None,
        platform_note="Apple Silicon macOS (arm64, optional mlx-lm extra)",
        setup_hint='pip install -e "pdf_qa_extraction[mlx]"',
        description="Gemma 4 E4B 4-bit via Apple Silicon MLX (on-device unified memory)",
    ),
}

_PRESET_ALIASES: Dict[str, str] = {
    "ollama-qwen35": "ollama-qwen3.5",
    "mlx-qwen35": "mlx-qwen3.5",
    "qwen3.5-ollama": "ollama-qwen3.5",
    "gemma4-ollama": "ollama-gemma4",
    "qwen3.5-mlx": "mlx-qwen3.5",
    "gemma4-mlx": "mlx-gemma4",
}


def list_presets() -> List[LocalPreset]:
    """Return all canonical local inference presets in canonical order."""
    return list(LOCAL_PRESETS.values())


def get_preset(name: str) -> LocalPreset:
    """Resolve a preset by canonical ID or friendly alias."""
    if not isinstance(name, str):
        valid = ", ".join(LOCAL_PRESETS.keys())
        raise ValueError(f"Unknown local preset {name!r}. Valid presets: {valid}")
    key = name.strip().lower().replace("_", "-")
    key = _PRESET_ALIASES.get(key, key)
    preset = LOCAL_PRESETS.get(key)
    if preset is None:
        valid = ", ".join(LOCAL_PRESETS.keys())
        raise ValueError(f"Unknown local preset {name!r}. Valid presets: {valid}")
    return preset


def resolve_local_preset(
    preset_name: str,
    *,
    model_override: Optional[str] = None,
    host_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve a local preset with optional model/host overrides and SSRF validation."""
    preset = get_preset(preset_name)
    model = (model_override or "").strip() or preset.model

    if preset.backend == "ollama":
        raw_host = (
            host_override
            or os.environ.get("OLLAMA_HOST")
            or preset.default_host
            or "http://127.0.0.1:11434"
        )
        host: Optional[str] = validate_loopback_url(raw_host)
    else:
        if host_override:
            raise ValueError("--host is only valid for Ollama presets, not on-device MLX")
        host = None

    return {
        "preset_id": preset.id,
        "backend": preset.backend,
        "model": model,
        "family": preset.family,
        "host": host,
        "platform_note": preset.platform_note,
        "setup_hint": preset.setup_hint,
        "description": preset.description,
    }


def format_presets_table() -> str:
    """Render a human-readable summary table of all local presets for CLI output."""
    presets = list_presets()
    headers = ("Preset", "Backend", "Family", "Model", "Setup")
    rows = [
        (p.id, p.backend, p.family, p.model, p.setup_hint)
        for p in presets
    ]
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows))
        for i in range(len(headers))
    ]

    def _fmt(cols: tuple[str, ...]) -> str:
        return "  ".join(col.ljust(widths[i]) for i, col in enumerate(cols)).rstrip()

    lines = [
        "Local inference presets (loopback Ollama & on-device Apple Silicon MLX):",
        "",
        _fmt(headers),
        _fmt(tuple("-" * w for w in widths)),
    ]
    for r in rows:
        lines.append(_fmt(r))

    lines.append("")
    lines.append("Details:")
    for p in presets:
        lines.append(f"  - {p.id}: {p.description}")
        lines.append(f"      Platform: {p.platform_note}")
    return "\n".join(lines)
