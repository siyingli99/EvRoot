from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor

from evroot.sensor.event_state import (
    ComparatorDiagnostics,
    EventBatch,
    EventState,
    sort_events_stable,
)


@dataclass
class ComparatorConfig:
    contrast_positive: float = 0.2
    contrast_negative: float = 0.2
    max_events_per_pixel_per_step: int = 16
    min_query_dt: float = 3.125e-5
    anchor_reconciliation: bool = True
    overflow_policy: str = "recursive_split"


def _empty_events(device) -> EventBatch:
    return EventBatch(
        x=torch.empty(0, dtype=torch.int32, device=device),
        y=torch.empty(0, dtype=torch.int32, device=device),
        t=torch.empty(0, dtype=torch.float64, device=device),
        p=torch.empty(0, dtype=torch.int8, device=device),
    )


class EventComparator:
    """Linear root-finding event comparator with multi-event + overflow split."""

    def __init__(self, cfg: ComparatorConfig):
        self.cfg = cfg

    def initialize(self, L: Tensor, t: float) -> EventState:
        return EventState(
            reference_signal=L.clone(),
            last_event_time=torch.full(L.shape, float(t), dtype=torch.float64, device=L.device),
            initialized=True,
        )

    def solve(
        self,
        L: Tensor,
        L_dot: Tensor,
        state: EventState,
        t_start: float,
        dt: float,
    ) -> Tuple[EventBatch, EventState, ComparatorDiagnostics]:
        if not state.initialized:
            raise RuntimeError("EventState not initialized")
        return self._solve_interval(L, L_dot, state, t_start, dt, do_anchor=True)

    def _anchor(
        self, L: Tensor, L_ref: Tensor, t_start: float
    ) -> Tuple[EventBatch, Tensor, int]:
        cfg = self.cfg
        device = L.device
        residual = L - L_ref
        parts = []
        count = 0
        H, W = L.shape
        safety = H * W * max(cfg.max_events_per_pixel_per_step, 1)
        while count < safety:
            need_pos = residual >= cfg.contrast_positive
            need_neg = residual <= -cfg.contrast_negative
            if not (bool(need_pos.any()) or bool(need_neg.any())):
                break
            if need_pos.any():
                ys, xs = torch.where(need_pos)
                n = int(ys.numel())
                parts.append(
                    EventBatch(
                        x=xs.to(torch.int32),
                        y=ys.to(torch.int32),
                        t=torch.full((n,), float(t_start), dtype=torch.float64, device=device),
                        p=torch.ones(n, dtype=torch.int8, device=device),
                    )
                )
                L_ref = L_ref.clone()
                L_ref[ys, xs] = L_ref[ys, xs] + cfg.contrast_positive
                residual = residual.clone()
                residual[ys, xs] = residual[ys, xs] - cfg.contrast_positive
                count += n
            if need_neg.any():
                ys, xs = torch.where(need_neg)
                n = int(ys.numel())
                parts.append(
                    EventBatch(
                        x=xs.to(torch.int32),
                        y=ys.to(torch.int32),
                        t=torch.full((n,), float(t_start), dtype=torch.float64, device=device),
                        p=-torch.ones(n, dtype=torch.int8, device=device),
                    )
                )
                L_ref = L_ref.clone()
                L_ref[ys, xs] = L_ref[ys, xs] - cfg.contrast_negative
                residual = residual.clone()
                residual[ys, xs] = residual[ys, xs] + cfg.contrast_negative
                count += n
        ev = EventBatch.concat(parts) if parts else _empty_events(device)
        return ev, L_ref, count

    def _emit_linear(
        self, L0: Tensor, Ld: Tensor, L_ref: Tensor, last_t: Tensor, t_start: float, dt: float
    ) -> Tuple[EventBatch, Tensor, Tensor, Tensor, bool]:
        cfg = self.cfg
        device = L0.device
        H, W = L0.shape
        L_ref = L_ref.clone()
        last_t = last_t.clone()
        xs_all, ys_all, ts_all, ps_all = [], [], [], []
        per_pixel = torch.zeros(H, W, dtype=torch.int32, device=device)
        Cp, Cn = cfg.contrast_positive, cfg.contrast_negative

        for _ in range(cfg.max_events_per_pixel_per_step):
            delta_pos = (L_ref + Cp - L0) / Ld
            delta_neg = (L_ref - Cn - L0) / Ld
            valid_pos = (Ld > 0) & (delta_pos > 0) & (delta_pos < dt) & torch.isfinite(delta_pos)
            valid_neg = (Ld < 0) & (delta_neg > 0) & (delta_neg < dt) & torch.isfinite(delta_neg)
            both = valid_pos & valid_neg
            take_pos = valid_pos & (~both | (delta_pos <= delta_neg))
            take_neg = valid_neg & (~both | (delta_neg < delta_pos))
            if not (bool(take_pos.any()) or bool(take_neg.any())):
                break
            if take_pos.any():
                ys, xs = torch.where(take_pos)
                dlt = delta_pos[ys, xs]
                xs_all.append(xs)
                ys_all.append(ys)
                ts_all.append(t_start + dlt.to(torch.float64))
                ps_all.append(torch.ones(ys.numel(), dtype=torch.int8, device=device))
                L_ref[ys, xs] = L_ref[ys, xs] + Cp
                last_t[ys, xs] = (t_start + dlt).to(torch.float64)
                per_pixel[ys, xs] += 1
            if take_neg.any():
                ys, xs = torch.where(take_neg)
                dlt = delta_neg[ys, xs]
                xs_all.append(xs)
                ys_all.append(ys)
                ts_all.append(t_start + dlt.to(torch.float64))
                ps_all.append(-torch.ones(ys.numel(), dtype=torch.int8, device=device))
                L_ref[ys, xs] = L_ref[ys, xs] - Cn
                last_t[ys, xs] = (t_start + dlt).to(torch.float64)
                per_pixel[ys, xs] += 1

        hit_max = per_pixel >= cfg.max_events_per_pixel_per_step
        rem_pos = hit_max & (Ld > 0) & torch.isfinite((L_ref + Cp - L0) / Ld)
        rem_pos = rem_pos & ((L_ref + Cp - L0) / Ld > 0) & ((L_ref + Cp - L0) / Ld < dt)
        rem_neg = hit_max & (Ld < 0) & torch.isfinite((L_ref - Cn - L0) / Ld)
        rem_neg = rem_neg & ((L_ref - Cn - L0) / Ld > 0) & ((L_ref - Cn - L0) / Ld < dt)
        overflow = bool(rem_pos.any() or rem_neg.any())

        if xs_all:
            ev = EventBatch(
                x=torch.cat(xs_all).to(torch.int32),
                y=torch.cat(ys_all).to(torch.int32),
                t=torch.cat(ts_all),
                p=torch.cat(ps_all),
            )
        else:
            ev = _empty_events(device)
        return ev, L_ref, last_t, per_pixel, overflow

    def _solve_interval(
        self,
        L: Tensor,
        L_dot: Tensor,
        state: EventState,
        t_start: float,
        dt: float,
        do_anchor: bool,
    ) -> Tuple[EventBatch, EventState, ComparatorDiagnostics]:
        cfg = self.cfg
        device = L.device
        L_ref = state.reference_signal
        last_t = state.last_event_time
        anchor_count = 0
        parts = []

        if do_anchor and cfg.anchor_reconciliation:
            aev, L_ref, anchor_count = self._anchor(L, L_ref, t_start)
            if not aev.empty():
                parts.append(aev)

        ev, L_ref, last_t, per_pixel, overflow = self._emit_linear(
            L, L_dot, L_ref, last_t, t_start, dt
        )

        if overflow:
            if dt <= cfg.min_query_dt * 1.01:
                raise RuntimeError(
                    f"Event overflow at t={t_start} dt={dt} <= min_query_dt; refusing silent truncation"
                )
            if cfg.overflow_policy != "recursive_split":
                raise RuntimeError("overflow without recursive_split policy")
            half = 0.5 * dt
            st0 = EventState(
                reference_signal=state.reference_signal.clone(),
                last_event_time=state.last_event_time.clone(),
                initialized=True,
            )
            e1, s1, d1 = self._solve_interval(L, L_dot, st0, t_start, half, do_anchor=do_anchor)
            L_mid = L + L_dot * half
            e2, s2, d2 = self._solve_interval(
                L_mid, L_dot, s1, t_start + half, half, do_anchor=False
            )
            merged = sort_events_stable(EventBatch.concat([e1, e2]))
            diag = ComparatorDiagnostics(
                overflow=True,
                events_emitted=len(merged),
                anchor_correction_count=d1.anchor_correction_count + d2.anchor_correction_count,
                max_events_in_pixel=max(d1.max_events_in_pixel, d2.max_events_in_pixel),
            )
            return merged, s2, diag

        if not ev.empty():
            parts.append(ev)
        out = sort_events_stable(EventBatch.concat(parts)) if parts else _empty_events(device)
        diag = ComparatorDiagnostics(
            overflow=False,
            events_emitted=len(out),
            anchor_correction_count=anchor_count,
            max_events_in_pixel=int(per_pixel.max().item()) if per_pixel.numel() else 0,
        )
        next_state = EventState(
            reference_signal=L_ref,
            last_event_time=last_t,
            initialized=True,
        )
        return out, next_state, diag
