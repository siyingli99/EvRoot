from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Tuple

from evroot.sensor.event_state import ComparatorDiagnostics, EventBatch, EventState


class StepPolicy(Protocol):
    def next_dt(self, t: float, end_time: float) -> float: ...


@dataclass
class FixedStepPolicy:
    query_dt: float

    def next_dt(self, t: float, end_time: float) -> float:
        return min(self.query_dt, end_time - t)


class SensorFrontend(Protocol):
    def __call__(self, log_luminance, dlog_luminance_dt):
        ...


class IdentitySensorFrontend:
    def __call__(self, log_luminance, dlog_luminance_dt):
        return log_luminance, dlog_luminance_dt


class ReadoutModel(Protocol):
    def accept(self, events: EventBatch) -> EventBatch: ...


class UnlimitedReadout:
    def accept(self, events: EventBatch) -> EventBatch:
        return events


class VisibilityScheduler(Protocol):
    def plan(self, *args, **kwargs): ...


class NoVisibilityScheduler:
    def plan(self, *args, **kwargs):
        return None
