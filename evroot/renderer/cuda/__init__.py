"""Sidecar CUDA tangent extension loader.

Build (done by scripts/setup_env.sh):
  cd evroot/renderer/cuda && python setup.py build_ext --inplace

The extension is looked up next to this file first, then on sys.path.
This package never patches gsplat site-packages.
"""
from __future__ import annotations

from typing import Any

_C: Any = None

try:
    from . import eventgs_cuda_tangent as _ext  # type: ignore

    _C = _ext
except Exception:
    try:
        import eventgs_cuda_tangent as _ext  # type: ignore

        _C = _ext
    except Exception:
        _C = None


def available() -> bool:
    return _C is not None
