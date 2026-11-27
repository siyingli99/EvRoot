from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import h5py
import numpy as np
import torch

from evroot.sensor.event_state import EventBatch


def read_events(path: str | Path) -> Tuple[EventBatch, Dict]:
    path = Path(path)
    with h5py.File(path, "r") as f:
        g = f["events"]
        batch = EventBatch(
            x=torch.from_numpy(np.array(g["x"], dtype=np.uint16)),
            y=torch.from_numpy(np.array(g["y"], dtype=np.uint16)),
            t=torch.from_numpy(np.array(g["t"], dtype=np.float64)),
            p=torch.from_numpy(np.array(g["p"], dtype=np.int8)),
        )
        attrs = {k: f.attrs[k] for k in f.attrs.keys()}
    return batch, attrs


class EventReader:
    """Read events.h5 into tensors + attrs (public API)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> Dict[str, Any]:
        batch, attrs = read_events(self.path)
        return {
            "events": {
                "x": batch.x,
                "y": batch.y,
                "t": batch.t,
                "p": batch.p,
            },
            "attrs": attrs,
            "batch": batch,
        }

    def read(self) -> Tuple[EventBatch, Dict]:
        return read_events(self.path)
