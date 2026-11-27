"""Cubic Hermite log-luminance trajectory and threshold crossing.

H(s) uses endpoint values (L0, L̇0, L1, L̇1) with s=(t-t0)/h ∈ [0,1].
Event boundary convention: (t0, t1] — include right endpoint, exclude left.

Multi-threshold jumps at a discontinuity (anchors) or coincident crossings would
otherwise emit identical (x, y, t, p) rows. Successive same-pixel events are
spaced by MULTI_EVENT_TIME_EPS (≪ dt_ref) so exact-bit uniqueness holds while
oracle matching (dt_ref~1e-5) is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch import Tensor

from evroot.sensor.event_state import EventBatch, EventState, sort_events_stable

# Sub-tick spacing for multi-fire at the same mathematical time (float64).
MULTI_EVENT_TIME_EPS = 1e-12


def hermite_eval(
    s: Tensor,
    L0: Tensor,
    Ld0: Tensor,
    L1: Tensor,
    Ld1: Tensor,
    h: float,
) -> Tensor:
    """Evaluate cubic Hermite H(s) for s in [0, 1] (broadcast-friendly)."""
    s2 = s * s
    s3 = s2 * s
    return (
        (2.0 * s3 - 3.0 * s2 + 1.0) * L0
        + (s3 - 2.0 * s2 + s) * (h * Ld0)
        + (-2.0 * s3 + 3.0 * s2) * L1
        + (s3 - s2) * (h * Ld1)
    )


def hermite_eval_derivative(
    s: Tensor,
    L0: Tensor,
    Ld0: Tensor,
    L1: Tensor,
    Ld1: Tensor,
    h: float,
) -> Tensor:
    """dH/ds (not dH/dt). dH/dt = H'(s) / h."""
    s2 = s * s
    return (
        (6.0 * s2 - 6.0 * s) * L0
        + (3.0 * s2 - 4.0 * s + 1.0) * (h * Ld0)
        + (-6.0 * s2 + 6.0 * s) * L1
        + (3.0 * s2 - 2.0 * s) * (h * Ld1)
    )


def hermite_value_bounds(
    L0: Tensor,
    Ld0: Tensor,
    L1: Tensor,
    Ld1: Tensor,
    h: float,
) -> Tuple[Tensor, Tensor]:
    """Exact per-pixel minimum and maximum of a cubic Hermite segment."""
    curve_min = torch.minimum(L0, L1)
    curve_max = torch.maximum(L0, L1)
    r1, r2 = hermite_stationary_points(L0, Ld0, L1, Ld1, h)
    for root in (r1, r2):
        valid = torch.isfinite(root) & (root > 0.0) & (root < 1.0)
        safe_root = torch.where(valid, root, torch.zeros_like(root))
        value = hermite_eval(safe_root, L0, Ld0, L1, Ld1, h)
        curve_min = torch.where(valid, torch.minimum(curve_min, value), curve_min)
        curve_max = torch.where(valid, torch.maximum(curve_max, value), curve_max)
    return curve_min, curve_max


def _H_scalar(s: float, L0: float, Ld0: float, L1: float, Ld1: float, h: float) -> float:
    s2 = s * s
    s3 = s2 * s
    return (
        (2.0 * s3 - 3.0 * s2 + 1.0) * L0
        + (s3 - 2.0 * s2 + s) * (h * Ld0)
        + (-2.0 * s3 + 3.0 * s2) * L1
        + (s3 - s2) * (h * Ld1)
    )


def _Hp_scalar(s: float, L0: float, Ld0: float, L1: float, Ld1: float, h: float) -> float:
    s2 = s * s
    return (
        (6.0 * s2 - 6.0 * s) * L0
        + (3.0 * s2 - 4.0 * s + 1.0) * (h * Ld0)
        + (-6.0 * s2 + 6.0 * s) * L1
        + (3.0 * s2 - 2.0 * s) * (h * Ld1)
    )


def _stationary_s(L0: float, Ld0: float, L1: float, Ld1: float, h: float) -> List[float]:
    """Interior roots of H'(s)=0 in (0,1)."""
    dL = L0 - L1
    A = 6.0 * dL + 3.0 * h * (Ld0 + Ld1)
    B = -6.0 * dL - 4.0 * h * Ld0 - 2.0 * h * Ld1
    C = h * Ld0
    eps = 1e-14
    out: List[float] = []
    if abs(A) < eps:
        if abs(B) > eps:
            r = -C / B
            if 0.0 < r < 1.0:
                out.append(r)
        return out
    disc = B * B - 4.0 * A * C
    if disc < 0.0:
        return out
    sd = disc**0.5
    for r in ((-B - sd) / (2.0 * A), (-B + sd) / (2.0 * A)):
        if 0.0 < r < 1.0:
            out.append(float(r))
    out.sort()
    # dedup
    dedup: List[float] = []
    for r in out:
        if not dedup or abs(dedup[-1] - r) > 1e-10:
            dedup.append(r)
    return dedup


def _bisect_crossing(
    s_lo: float,
    s_hi: float,
    target: float,
    L0: float,
    Ld0: float,
    L1: float,
    Ld1: float,
    h: float,
    *,
    upcrossing: bool,
    include_hi: bool,
    atol: float,
    max_iter: int = 60,
) -> Optional[float]:
    """Find threshold crossing on (s_lo, s_hi] (or open hi) with direction constraint."""
    Ha = _H_scalar(s_lo, L0, Ld0, L1, Ld1, h)
    Hb = _H_scalar(s_hi, L0, Ld0, L1, Ld1, h)
    fa, fb = Ha - target, Hb - target

    # Near-exact right endpoint under (t0,t1] (float32 L1 vs float threshold)
    if include_hi and abs(Hb - target) <= atol:
        if upcrossing and Ha < target + atol:
            return s_hi
        if (not upcrossing) and Ha > target - atol:
            return s_hi

    # Need a sign change consistent with direction
    if upcrossing:
        if not (Ha < target - atol and Hb >= target - atol):
            return None
    else:
        if not (Ha > target + atol and Hb <= target + atol):
            return None

    a, b = s_lo, s_hi
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fm = _H_scalar(mid, L0, Ld0, L1, Ld1, h) - target
        if fm == 0.0:
            s = mid
            break
        if upcrossing:
            if fm < 0.0:
                a = mid
            else:
                b = mid
        else:
            if fm > 0.0:
                a = mid
            else:
                b = mid
        s = b if upcrossing else b
        if (b - a) * h <= 1e-11:
            s = b if include_hi else 0.5 * (a + b)
            break
    else:
        s = b if include_hi else 0.5 * (a + b)

    if s <= s_lo + 1e-15:
        return None
    if include_hi:
        s = min(s, s_hi)
    elif s >= s_hi - 1e-15:
        return None

    # Final direction check via derivative / local samples
    hp = _Hp_scalar(s, L0, Ld0, L1, Ld1, h)
    if upcrossing and hp < -1e-9:
        return None
    if (not upcrossing) and hp > 1e-9:
        return None
    return s


def _earliest_crossing(
    L0: float,
    Ld0: float,
    L1: float,
    Ld1: float,
    h: float,
    target: float,
    *,
    upcrossing: bool,
    atol: float,
    s_after: float = 0.0,
    breaks: Optional[List[float]] = None,
) -> Optional[float]:
    """Earliest root of H(s)=target with the given direction, strictly after ``s_after``.

    The cursor is part of the search, not a post-filter on the global earliest root.
    A past root must not hide a later crossing of the same threshold.
    """
    if breaks is None:
        stats = _stationary_s(L0, Ld0, L1, Ld1, h)
        breaks = [0.0] + stats + [1.0]
    best: Optional[float] = None
    for i in range(len(breaks) - 1):
        a, b = breaks[i], breaks[i + 1]
        if b - a <= 1e-18:
            continue
        if b <= s_after + 1e-15:
            continue
        include_hi = i == len(breaks) - 2
        r = _bisect_crossing(
            a,
            b,
            target,
            L0,
            Ld0,
            L1,
            Ld1,
            h,
            upcrossing=upcrossing,
            include_hi=include_hi,
            atol=atol,
        )
        if r is not None and r > s_after + 1e-15:
            if best is None or r < best:
                best = r
    return best


@dataclass
class HermiteSolveResult:
    events: EventBatch
    reference_signal: Tensor
    last_event_time: Tensor
    max_events_in_pixel: int
    overflow: bool
    overflow_mask: Tensor
    # Conservative per-pixel certificate from the cubic Bezier control hull:
    # true means that this interval can reach at least one next threshold.
    event_risk_mask: Tensor
    anchor_correction_count: int = 0
    unresolved: bool = False


@dataclass
class HermiteIntervalClassification:
    event_risk_mask: Tensor
    overflow_candidate_mask: Tensor
    event_count_upper_bound: Tensor


def classify_hermite_interval(
    L0: Tensor,
    Ld0: Tensor,
    L1: Tensor,
    Ld1: Tensor,
    state: EventState,
    h: float,
    *,
    contrast_positive: float = 0.2,
    contrast_negative: float = 0.2,
    max_events_per_pixel: int = 16,
) -> HermiteIntervalClassification:
    """Conservatively classify event risk and possible cap overflow.

    A cubic Bezier's total variation is bounded by the length of its control
    polygon.  Adding the initial signal/reference gap therefore gives a safe
    upper bound on how many contrast steps a pixel can consume.  The bound is
    used only to avoid solving pixels that cannot possibly overflow; exact
    overflow is still confirmed by :func:`solve_hermite_interval`.
    """
    h = float(h)
    Cp, Cn = float(contrast_positive), float(contrast_negative)
    atol = max(1e-6, 1e-5 * max(Cp, Cn, 1e-6)) if L0.dtype == torch.float32 else 1e-12
    Lref = state.reference_signal
    b0 = L0
    b1 = L0 + (h / 3.0) * Ld0
    b2 = L1 - (h / 3.0) * Ld1
    b3 = L1
    curve_min = torch.minimum(torch.minimum(b0, b1), torch.minimum(b2, b3))
    curve_max = torch.maximum(torch.maximum(b0, b1), torch.maximum(b2, b3))
    residual = L0 - Lref
    risk = (
        (residual >= Cp - atol)
        | (residual <= -Cn + atol)
        | (curve_max >= Lref + Cp - atol)
        | (curve_min <= Lref - Cn + atol)
    )
    variation_bound = (
        residual.abs()
        + (b1 - b0).abs()
        + (b2 - b1).abs()
        + (b3 - b2).abs()
    )
    cmin = max(min(Cp, Cn), 1e-12)
    event_upper = torch.ceil((variation_bound + atol) / cmin).to(torch.int32)
    candidates = risk & (event_upper > int(max_events_per_pixel))
    return HermiteIntervalClassification(
        event_risk_mask=risk,
        overflow_candidate_mask=candidates,
        event_count_upper_bound=event_upper,
    )


def solve_hermite_interval(
    L0: Tensor,
    Ld0: Tensor,
    L1: Tensor,
    Ld1: Tensor,
    state: EventState,
    t0: float,
    t1: float,
    *,
    contrast_positive: float = 0.2,
    contrast_negative: float = 0.2,
    max_events_per_pixel: int = 16,
    do_anchor: bool = True,
    complete_polynomial: bool = False,
    sort_output: bool = True,
) -> HermiteSolveResult:
    """Emit events on (t0, t1] using cubic Hermite H(s) per pixel."""
    if t1 <= t0:
        raise ValueError(f"empty interval [{t0}, {t1}]")
    h = float(t1 - t0)
    device = L0.device
    Ht, Wt = L0.shape
    L_ref = state.reference_signal.clone()
    last_t = state.last_event_time.clone()
    Cp, Cn = float(contrast_positive), float(contrast_negative)
    # Tolerate float32 endpoint quantization vs Python float thresholds
    atol = max(1e-6, 1e-5 * max(Cp, Cn, 1e-6)) if L0.dtype == torch.float32 else 1e-12

    xs_all: List[Tensor] = []
    ys_all: List[Tensor] = []
    ts_all: List[Tensor] = []
    ps_all: List[Tensor] = []
    per_pixel = torch.zeros(Ht, Wt, dtype=torch.int32, device=device)
    anchor_count = 0

    if do_anchor:
        residual = L0 - L_ref
        safety = Ht * Wt * max(max_events_per_pixel, 1)
        # Per-pixel sub-tick index so multi-threshold anchors are not exact-bit dups.
        anchor_slot = torch.zeros(Ht, Wt, dtype=torch.int32, device=device)
        while anchor_count < safety:
            need_pos = residual >= Cp
            need_neg = residual <= -Cn
            if not (bool(need_pos.any()) or bool(need_neg.any())):
                break
            if need_pos.any():
                ys, xs = torch.where(need_pos)
                n = int(ys.numel())
                slots = anchor_slot[ys, xs]
                t_emit = float(t0) + slots.to(torch.float64) * MULTI_EVENT_TIME_EPS
                xs_all.append(xs.to(torch.int32))
                ys_all.append(ys.to(torch.int32))
                ts_all.append(t_emit)
                ps_all.append(torch.ones(n, dtype=torch.int8, device=device))
                L_ref[ys, xs] = L_ref[ys, xs] + Cp
                residual = residual.clone()
                residual[ys, xs] = residual[ys, xs] - Cp
                last_t[ys, xs] = t_emit
                anchor_slot[ys, xs] = slots + 1
                anchor_count += n
                per_pixel[ys, xs] += 1
            if need_neg.any():
                ys, xs = torch.where(need_neg)
                n = int(ys.numel())
                slots = anchor_slot[ys, xs]
                t_emit = float(t0) + slots.to(torch.float64) * MULTI_EVENT_TIME_EPS
                xs_all.append(xs.to(torch.int32))
                ys_all.append(ys.to(torch.int32))
                ts_all.append(t_emit)
                ps_all.append(-torch.ones(n, dtype=torch.int8, device=device))
                L_ref[ys, xs] = L_ref[ys, xs] - Cn
                residual = residual.clone()
                residual[ys, xs] = residual[ys, xs] + Cn
                last_t[ys, xs] = t_emit
                anchor_slot[ys, xs] = slots + 1
                anchor_count += n
                per_pixel[ys, xs] += 1

    # One packed device-to-host transfer is substantially cheaper than seven
    # individually synchronizing ``.cpu()`` calls for every small ROI leaf.
    # Use float64 for the packed buffer so last-event timestamps retain their
    # precision; integer counts are exact at the configured event caps.
    packed_c = torch.stack(
        (
            L0.detach().double(),
            Ld0.detach().double(),
            L1.detach().double(),
            Ld1.detach().double(),
            L_ref.detach().double(),
            last_t.detach().double(),
            per_pixel.detach().double(),
        ),
        dim=0,
    ).cpu()
    L0_c, Ld0_c, L1_c, Ld1_c, Lref_c, last_c = packed_c[:6]
    count_c = packed_c[6].to(torch.int32)
    # Exact cubic extrema make the root-search prefilter much tighter than the
    # Bezier control hull while preserving identical crossing semantics.
    curve_min, curve_max = hermite_value_bounds(L0_c, Ld0_c, L1_c, Ld1_c, h)
    risk_c = (curve_max >= (Lref_c + Cp - atol)) | (
        curve_min <= (Lref_c - Cn + atol)
    )
    overflow = False
    overflow_mask_c = torch.zeros(Ht, Wt, dtype=torch.bool)
    unresolved = False
    root_xs: List[int] = []
    root_ys: List[int] = []
    root_ts: List[float] = []
    root_ps: List[int] = []
    # Resource batch size must not change ideal crossing semantics.
    # complete_polynomial keeps emitting until no future root remains.
    event_cap = int(max_events_per_pixel)

    def _cursor_s(prev: float) -> float:
        return max(0.0, (float(prev) - float(t0)) / h)

    for linear_idx in torch.nonzero(risk_c.reshape(-1), as_tuple=False).reshape(-1).tolist():
            y, x = divmod(int(linear_idx), Wt)
            l0 = float(L0_c[y, x])
            ld0 = float(Ld0_c[y, x])
            l1 = float(L1_c[y, x])
            ld1 = float(Ld1_c[y, x])
            href = float(Lref_c[y, x])
            emitted = int(count_c[y, x])
            prev_t = float(last_c[y, x])
            breaks = [0.0] + _stationary_s(l0, ld0, l1, ld1, h) + [1.0]
            exhausted = False
            while emitted < event_cap:
                s_min = _cursor_s(prev_t)
                sp = _earliest_crossing(
                    l0, ld0, l1, ld1, h, href + Cp, upcrossing=True, atol=atol,
                    s_after=s_min, breaks=breaks
                )
                sn = _earliest_crossing(
                    l0, ld0, l1, ld1, h, href - Cn, upcrossing=False, atol=atol,
                    s_after=s_min, breaks=breaks
                )
                cand = []
                if sp is not None:
                    cand.append((sp, +1, Cp))
                if sn is not None:
                    cand.append((sn, -1, -Cn))
                if not cand:
                    exhausted = True
                    break
                cand.sort(key=lambda z: (z[0], -z[1]))  # earlier; + before - on tie
                s_e, pol, dref = cand[0]
                t_e = t0 + s_e * h
                # Identical float timestamp (coincident multi-threshold): sub-tick unique.
                # This is a disambiguation, not a physical readout model.
                if abs(t_e - prev_t) <= 1e-18:
                    t_e = prev_t + MULTI_EVENT_TIME_EPS
                root_xs.append(x)
                root_ys.append(y)
                root_ts.append(t_e)
                root_ps.append(pol)
                href = href + dref
                last_c[y, x] = t_e
                prev_t = t_e
                Lref_c[y, x] = href
                emitted += 1
                count_c[y, x] = emitted
            if not exhausted:
                s_min = _cursor_s(prev_t)
                sp = _earliest_crossing(
                    l0, ld0, l1, ld1, h, href + Cp, upcrossing=True, atol=atol,
                    s_after=s_min, breaks=breaks
                )
                sn = _earliest_crossing(
                    l0, ld0, l1, ld1, h, href - Cn, upcrossing=False, atol=atol,
                    s_after=s_min, breaks=breaks
                )
                if sp is not None or sn is not None:
                    # Remaining future roots. A batch cap is not an ideal-event cutoff.
                    overflow = True
                    overflow_mask_c[y, x] = True
                    if complete_polynomial:
                        unresolved = True

    updated = torch.stack((Lref_c, last_c), dim=0).to(device=device)
    L_ref = updated[0].to(dtype=L0.dtype)
    last_t = updated[1]

    if root_ts:
        root_data = torch.tensor(
            (root_xs, root_ys, root_ts, root_ps), dtype=torch.float64
        ).to(device=device)
        xs_all.append(root_data[0].to(torch.int32))
        ys_all.append(root_data[1].to(torch.int32))
        ts_all.append(root_data[2])
        ps_all.append(root_data[3].to(torch.int8))

    if xs_all:
        ev = EventBatch(
            x=torch.cat(xs_all).to(torch.int32),
            y=torch.cat(ys_all).to(torch.int32),
            t=torch.cat(ts_all),
            p=torch.cat(ps_all),
        )
        if sort_output:
            ev = sort_events_stable(ev)
    else:
        ev = EventBatch(
            x=torch.empty(0, dtype=torch.int32, device=device),
            y=torch.empty(0, dtype=torch.int32, device=device),
            t=torch.empty(0, dtype=torch.float64, device=device),
            p=torch.empty(0, dtype=torch.int8, device=device),
        )

    masks = torch.stack((overflow_mask_c, risk_c), dim=0).to(device=device)
    return HermiteSolveResult(
        events=ev,
        reference_signal=L_ref,
        last_event_time=last_t,
        max_events_in_pixel=int(count_c.max().item()) if count_c.numel() else 0,
        overflow=overflow,
        overflow_mask=masks[0],
        event_risk_mask=masks[1],
        anchor_correction_count=anchor_count,
        unresolved=unresolved,
    )


def solve_hermite_interval_update_state(
    L0: Tensor,
    Ld0: Tensor,
    L1: Tensor,
    Ld1: Tensor,
    state: EventState,
    t0: float,
    t1: float,
    **kwargs,
) -> Tuple[EventBatch, EventState, HermiteSolveResult]:
    res = solve_hermite_interval(L0, Ld0, L1, Ld1, state, t0, t1, **kwargs)
    next_state = EventState(
        reference_signal=res.reference_signal,
        last_event_time=res.last_event_time,
        initialized=True,
    )
    return res.events, next_state, res


# Keep tensor API aliases used by diagnosis / stationary diagnostics
def hermite_stationary_points(
    L0: Tensor, Ld0: Tensor, L1: Tensor, Ld1: Tensor, h: float
) -> Tuple[Tensor, Tensor]:
    dL = L0 - L1
    A = 6.0 * dL + 3.0 * h * (Ld0 + Ld1)
    B = -6.0 * dL - 4.0 * h * Ld0 - 2.0 * h * Ld1
    C = h * Ld0
    disc = B * B - 4.0 * A * C
    sqrt_d = torch.sqrt(torch.clamp(disc, min=0.0))
    two_a = 2.0 * A
    eps = 1e-12
    linear = torch.abs(A) < eps
    r1 = torch.where(
        linear,
        torch.where(torch.abs(B) > eps, -C / B, torch.full_like(C, float("nan"))),
        (-B - sqrt_d) / two_a,
    )
    r2 = torch.where(linear, torch.full_like(C, float("nan")), (-B + sqrt_d) / two_a)
    r1 = torch.where((disc < 0) | ~torch.isfinite(r1), torch.full_like(r1, float("nan")), r1)
    r2 = torch.where((disc < 0) | ~torch.isfinite(r2), torch.full_like(r2, float("nan")), r2)
    return r1, r2
