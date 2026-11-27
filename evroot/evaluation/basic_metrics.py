from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch

from evroot.sensor.event_state import EventBatch


def basic_metrics(batch: EventBatch, duration: float, width: int, height: int) -> Dict[str, Any]:
    n = len(batch)
    if n == 0:
        return {
            "event_count": 0,
            "positive_count": 0,
            "negative_count": 0,
            "positive_ratio": 0.0,
            "events_per_second": 0.0,
            "active_pixel_ratio": 0.0,
            "unique_timestamp_count": 0,
            "unique_timestamp_ratio": 0.0,
            "maximum_events_at_same_timestamp": 0,
        }
    p = batch.p.cpu().numpy()
    pos = int((p > 0).sum())
    neg = int((p < 0).sum())
    t = batch.t.cpu().numpy()
    uniq, counts = np.unique(t, return_counts=True)
    x = batch.x.cpu().numpy().astype(np.int64)
    y = batch.y.cpu().numpy().astype(np.int64)
    pix = y * width + x
    active = np.unique(pix).size
    return {
        "event_count": n,
        "positive_count": pos,
        "negative_count": neg,
        "positive_ratio": pos / max(n, 1),
        "events_per_second": n / max(duration, 1e-12),
        "active_pixel_ratio": active / max(width * height, 1),
        "unique_timestamp_count": int(uniq.size),
        "unique_timestamp_ratio": float(uniq.size) / max(n, 1),
        "maximum_events_at_same_timestamp": int(counts.max()),
    }
