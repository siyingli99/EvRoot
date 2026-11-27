from __future__ import annotations

import numpy as np
import torch

from evroot.sensor.event_state import EventBatch


def event_count_map(batch: EventBatch, width: int, height: int, polarity: int | None = None) -> np.ndarray:
    m = np.zeros((height, width), dtype=np.float64)
    if batch.empty():
        return m
    x = batch.x.cpu().numpy()
    y = batch.y.cpu().numpy()
    p = batch.p.cpu().numpy()
    if polarity is not None:
        mask = p == polarity
        x, y = x[mask], y[mask]
    np.add.at(m, (y, x), 1)
    return m


def event_voxel_grid(
    batch: EventBatch,
    width: int,
    height: int,
    start_time: float,
    end_time: float,
    bins: int = 10,
) -> np.ndarray:
    """[bins, H, W] signed counts (+pos -neg)."""
    grid = np.zeros((bins, height, width), dtype=np.float64)
    if batch.empty():
        return grid
    t = batch.t.cpu().numpy()
    x = batch.x.cpu().numpy()
    y = batch.y.cpu().numpy()
    p = batch.p.cpu().numpy().astype(np.float64)
    dur = max(end_time - start_time, 1e-12)
    idx = np.clip(((t - start_time) / dur * bins).astype(np.int64), 0, bins - 1)
    np.add.at(grid, (idx, y, x), p)
    return grid
