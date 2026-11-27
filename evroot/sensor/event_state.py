from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class EventState:
    reference_signal: Tensor  # [H, W]
    last_event_time: Tensor  # [H, W]
    initialized: bool = False


@dataclass
class ComparatorDiagnostics:
    overflow: bool = False
    events_emitted: int = 0
    anchor_correction_count: int = 0
    max_events_in_pixel: int = 0


def _coord_tensor(t: Tensor) -> Tensor:
    """Store pixel coords as int32; PyTorch CPU lacks uint16 indexing."""
    if t.dtype == torch.uint16:
        return t.to(torch.int32)
    return t


@dataclass
class EventBatch:
    x: Tensor  # int32 pixel coords (accepts uint16 input)
    y: Tensor
    t: Tensor  # float64
    p: Tensor  # int8 {-1, +1}

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _coord_tensor(self.x))
        object.__setattr__(self, "y", _coord_tensor(self.y))

    def __len__(self) -> int:
        return int(self.t.numel())

    def empty(self) -> bool:
        return self.t.numel() == 0

    @staticmethod
    def concat(batches: list["EventBatch"]) -> "EventBatch":
        nonempty = [b for b in batches if not b.empty()]
        if not nonempty:
            return EventBatch(
                x=torch.empty(0, dtype=torch.int32),
                y=torch.empty(0, dtype=torch.int32),
                t=torch.empty(0, dtype=torch.float64),
                p=torch.empty(0, dtype=torch.int8),
            )
        return EventBatch(
            x=torch.cat([b.x for b in nonempty]),
            y=torch.cat([b.y for b in nonempty]),
            t=torch.cat([b.t for b in nonempty]),
            p=torch.cat([b.p for b in nonempty]),
        )


def sort_events_stable(batch: EventBatch) -> EventBatch:
    """Global ascending time; ties broken by y -> x -> polarity."""
    if batch.empty():
        return batch
    x = batch.x.to(torch.int64)
    y = batch.y.to(torch.int64)
    t, p = batch.t, batch.p
    order = torch.argsort((p > 0).to(torch.int64), stable=True)
    x, y, t, p = x[order], y[order], t[order], p[order]
    order = torch.argsort(x, stable=True)
    x, y, t, p = x[order], y[order], t[order], p[order]
    order = torch.argsort(y, stable=True)
    x, y, t, p = x[order], y[order], t[order], p[order]
    order = torch.argsort(t, stable=True)
    return EventBatch(
        x=x[order].to(torch.int32),
        y=y[order].to(torch.int32),
        t=t[order],
        p=p[order],
    )
