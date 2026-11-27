"""Fail if a production render calls the stock RGB renderer.

Oracle and frame baselines may render RGB. The direct event path must not.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

_forbid = False


def production_rgb_forbidden() -> bool:
    return _forbid


@contextmanager
def forbid_production_rgb() -> Iterator[None]:
    global _forbid
    prev = _forbid
    _forbid = True
    try:
        yield
    finally:
        _forbid = prev


def note_rgb_render(caller: str) -> None:
    if _forbid:
        raise RuntimeError(
            f"production path called RGB render via {caller}; "
            "RGB is allowed only in an independent oracle/baseline"
        )
