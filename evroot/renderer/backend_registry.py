"""Production backend registry.

Canonical names
---------------
- analytic_torch_cuda  (legacy: cuda_torch) — parity/debug path
- analytic_fused_cuda  (legacy: cuda_tangent) — locked production path
- reference            — CPU/GPU torch reference

Formal runs must record metadata with fallback_used=false (no silent fallback).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

# Canonical -> accepted aliases (including legacy)
CANONICAL_BACKENDS: Dict[str, List[str]] = {
    "reference": ["reference", "torch_reference"],
    "analytic_torch_cuda": ["analytic_torch_cuda", "cuda_torch"],
    "analytic_fused_cuda": ["analytic_fused_cuda", "cuda_tangent", "cuda"],
}

# Reverse map alias -> canonical
_ALIAS_TO_CANONICAL: Dict[str, str] = {}
for canon, aliases in CANONICAL_BACKENDS.items():
    for a in aliases:
        _ALIAS_TO_CANONICAL[a] = canon

# Wire to render_event_signal_tangent legacy backend keys
_CANONICAL_TO_RENDER_KEY: Dict[str, str] = {
    "reference": "reference",
    "analytic_torch_cuda": "cuda_torch",
    "analytic_fused_cuda": "cuda_tangent",
}

PRODUCTION_LOCKED = "analytic_fused_cuda"
EXPERIMENTAL = ("analytic_torch_cuda",)


@dataclass
class BackendRunMetadata:
    backend: str
    backend_canonical: str
    backend_legacy: str
    fallback_used: bool
    version: str
    commit: str
    status: str  # production | experimental | reference
    dirty: bool = False
    protocol_version: str = "1"
    config_sha256: str = ""
    extension_source_sha256: str = ""
    extension_binary_path: str = ""
    extension_binary_sha256: str = ""
    python_executable: str = ""
    python_prefix: str = ""
    torch_path: str = ""
    torch_version: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def write_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")


def resolve_backend(name: str) -> str:
    """Return canonical backend name; raise if unknown."""
    key = str(name).strip()
    if key not in _ALIAS_TO_CANONICAL:
        raise ValueError(
            f"unknown backend={name!r}; expected one of "
            f"{sorted(set(_ALIAS_TO_CANONICAL))}"
        )
    return _ALIAS_TO_CANONICAL[key]


def render_backend_key(name: str) -> str:
    """Map user/config name to event_signal_tangent backend key."""
    return _CANONICAL_TO_RENDER_KEY[resolve_backend(name)]


def backend_status(name: str) -> str:
    canon = resolve_backend(name)
    if canon == PRODUCTION_LOCKED:
        return "production"
    if canon in EXPERIMENTAL:
        return "experimental"
    return "reference"


def assert_formal_backend(requested: str, configured: str) -> str:
    """Require the requested backend to match the locked production protocol."""
    requested_canonical = resolve_backend(requested)
    configured_canonical = resolve_backend(configured)
    if requested_canonical != configured_canonical:
        raise RuntimeError(
            "formal backend override does not match config: "
            f"requested={requested_canonical}, configured={configured_canonical}"
        )
    if requested_canonical != PRODUCTION_LOCKED:
        raise RuntimeError(
            f"formal backend must be {PRODUCTION_LOCKED}, got {requested_canonical}"
        )
    return requested_canonical


def _git_commit(repo: Optional[Path] = None) -> str:
    root = Path(repo) if repo is not None else Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def _git_dirty(repo: Optional[Path] = None) -> bool:
    root = Path(repo) if repo is not None else Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return True
    return bool(out.strip())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extension_source_digest(repo: Optional[Path] = None) -> str:
    root = Path(repo) if repo is not None else Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for rel in (
        "evroot/renderer/cuda/tangent_forward.cu",
        "evroot/renderer/cuda/bindings.cpp",
        "evroot/renderer/cuda/setup.py",
    ):
        path = root / rel
        if not path.is_file():
            return ""
        h.update(rel.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def _loaded_extension_info() -> tuple[str, str]:
    try:
        from evroot.renderer.cuda_tangent_rasterizer import _try_load_cuda_ext

        extension = _try_load_cuda_ext()
        if extension is None or not getattr(extension, "__file__", None):
            return "", ""
        path = Path(extension.__file__).resolve()
        return str(path), _sha256_file(path)
    except Exception:  # noqa: BLE001
        return "", ""


def _runtime_info(*, require_active_prefix: bool) -> tuple[str, str, str, str]:
    import torch

    executable = str(Path(sys.executable).resolve())
    prefix = Path(sys.prefix).resolve()
    torch_path = Path(torch.__file__).resolve()
    if require_active_prefix and prefix not in torch_path.parents:
        raise RuntimeError(
            "formal run resolved PyTorch outside the active Python prefix: "
            f"torch={torch_path}, prefix={prefix}. Set PYTHONNOUSERSITE=1 and rerun."
        )
    return executable, str(prefix), str(torch_path), str(torch.__version__)


def make_run_metadata(
    backend: str,
    *,
    version: str = "1.0",
    fallback_used: bool = False,
    commit: Optional[str] = None,
    require_clean: bool = False,
    protocol_version: str = "1",
    config_sha256: str = "",
    extension_source_sha256: str = "",
) -> BackendRunMetadata:
    if fallback_used:
        raise RuntimeError(
            "formal runs forbid silent fallback (fallback_used must be false); "
            "fix and abort instead"
        )
    dirty = _git_dirty()
    if require_clean and dirty:
        raise RuntimeError(
            "formal run refuses a dirty worktree; commit the protocol before writing outputs"
        )
    canon = resolve_backend(backend)
    python_executable, python_prefix, torch_path, torch_version = _runtime_info(
        require_active_prefix=require_clean
    )
    extension_binary_path, extension_binary_sha256 = _loaded_extension_info()
    return BackendRunMetadata(
        backend=str(backend),
        backend_canonical=canon,
        backend_legacy=_CANONICAL_TO_RENDER_KEY[canon],
        fallback_used=False,
        version=version,
        commit=commit if commit is not None else _git_commit(),
        status=backend_status(canon),
        dirty=dirty,
        protocol_version=protocol_version,
        config_sha256=config_sha256,
        extension_source_sha256=extension_source_sha256 or _extension_source_digest(),
        extension_binary_path=extension_binary_path,
        extension_binary_sha256=extension_binary_sha256,
        python_executable=python_executable,
        python_prefix=python_prefix,
        torch_path=torch_path,
        torch_version=torch_version,
    )
