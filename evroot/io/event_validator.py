from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from evroot.sensor.event_state import EventBatch


def validate_events(
    batch: EventBatch,
    width: int,
    height: int,
    start_time: float | None = None,
    end_time: float | None = None,
) -> List[str]:
    errors: List[str] = []
    if batch.empty():
        return errors
    x = batch.x.cpu().numpy()
    y = batch.y.cpu().numpy()
    t = batch.t.cpu().numpy()
    p = batch.p.cpu().numpy()
    if np.any(x >= width) or np.any(y >= height):
        errors.append("coordinate out of bounds")
    if np.any(~np.isfinite(t)):
        errors.append("non-finite timestamps")
    if np.any(np.diff(t) < 0):
        errors.append("timestamps not non-decreasing")
    if not np.all(np.isin(p, [-1, 1])):
        errors.append("polarity must be in {-1,+1}")
    if start_time is not None and t.min() < start_time - 1e-9:
        errors.append("timestamp before start_time")
    if end_time is not None and t.max() > end_time + 1e-9:
        errors.append("timestamp after end_time")
    return errors


def validate_events_h5(path: str | Path) -> Dict[str, Any]:
    """Validate an events.h5 file; return {ok, errors, event_count, ...}."""
    from evroot.io.event_reader import read_events

    path = Path(path)
    batch, attrs = read_events(path)
    width = int(attrs.get("width", 0))
    height = int(attrs.get("height", 0))
    start_time = float(attrs["start_time"]) if "start_time" in attrs else None
    end_time = float(attrs["end_time"]) if "end_time" in attrs else None
    errors = validate_events(batch, width, height, start_time, end_time)
    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "event_count": len(batch),
        "width": width,
        "height": height,
    }


def polarity_01_to_signed(p: np.ndarray) -> np.ndarray:
    """Map v2e {0,1} to {-1,+1}."""
    p = p.astype(np.int8)
    out = np.where(p > 0, np.int8(1), np.int8(-1))
    return out
