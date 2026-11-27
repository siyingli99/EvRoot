"""Error-controlled global adaptive Hermite temporal integration."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from evroot.sensor.event_state import EventBatch, EventState, sort_events_stable
from evroot.time_models.error_features import accept_interval, compute_interval_error_features
from evroot.time_models.hermite import hermite_eval, solve_hermite_interval


RenderFn = Callable[[float], Tuple[Tensor, Tensor]]
# render(t) -> (L, Ldot)


def _nearest_rank_p95(values: List[float]) -> float:
    xs = sorted(float(v) for v in values)
    if not xs:
        return float("nan")
    idx = min(len(xs) - 1, max(0, math.ceil(0.95 * len(xs)) - 1))
    return float(xs[idx])


@dataclass
class AdaptiveConfig:
    base_dt: float = 5.0e-4
    min_dt: float = 3.125e-5
    max_subdivision_depth: int = 4
    error_ratio: float = 0.10
    curve_ratio: float = 0.20
    contrast_positive: float = 0.2
    contrast_negative: float = 0.2
    max_events_per_pixel: int = 16
    complete_polynomial_event_cap: int = 4096
    spatial_refinement: str = "off"
    tile_size: int = 16
    max_roi_rectangles_per_query: int = 4
    roi_full_frame_threshold: float = 0.90
    visibility_aware: bool = False
    # q99.9 is a quality-cost policy, not a per-pixel error certificate.
    # midpoint_probe_mode: off | flat_only | always | split_verify.
    # flat_only probes only endpoint-alias intervals (all r_* near 0). Other
    # accepted intervals are counted in n_unprobed_accepted, not silently certified.
    midpoint_probe: bool = True
    midpoint_probe_mode: str = "flat_only"
    probe_flat_ratio: float = 0.01
    # Formal runs abort instead of carrying a truncated reference forward.
    fail_on_unresolved: bool = True
    record_leaves: bool = False


@dataclass
class AdaptiveDiagnostics:
    n_base_intervals: int = 0
    n_accepted_intervals: int = 0
    n_queries: int = 0  # raw full-frame endpoint renders, including initialization
    n_initialization_queries: int = 0
    n_min_dt_hits: int = 0  # accepted leaves whose duration is at min_dt
    n_accepted_at_min_dt: int = 0
    n_forced_by_error: int = 0
    n_unresolved_overflow: int = 0
    n_midpoint_rejects: int = 0
    n_split_verification_accepts: int = 0
    n_split_verification_rejects: int = 0
    n_probe_queries: int = 0
    # Spatial schedulers report actual cropped renders as raw calls above and
    # charge their pixel area as full-frame-equivalent (FFE) queries here.
    query_cost_mode: str = "full_frame_calls"
    endpoint_query_ffe: float = 0.0
    probe_query_ffe: float = 0.0
    initialization_query_ffe: float = 0.0
    n_full_frame_renders: int = 0
    n_roi_renders: int = 0
    n_unprobed_accepted: int = 0
    max_depth: int = 0
    overflow_splits: int = 0
    overflow_records: List[Dict[str, Any]] = field(default_factory=list)
    anchor_correction_count: int = 0
    query_times: List[float] = field(default_factory=list)
    # Endpoint renders newly charged to each base interval.
    base_interval_new_queries: List[int] = field(default_factory=list)
    # Residual probes that stayed probes (a promoted probe is an endpoint, counted once).
    base_interval_probe_queries: List[int] = field(default_factory=list)
    base_interval_total_queries: List[int] = field(default_factory=list)
    base_interval_endpoint_ffe: List[float] = field(default_factory=list)
    base_interval_probe_ffe: List[float] = field(default_factory=list)
    base_interval_total_ffe: List[float] = field(default_factory=list)
    base_weight: float = 0.0
    q_includes_initial_endpoint: bool = False
    # q99.9 accept is not a per-pixel guarantee; tail stats are reported separately.
    accept_policy: str = "q999_endpoint_plus_midpoint_probe"
    leaves: List[Dict[str, Any]] = field(default_factory=list)
    # Cached terminal endpoint for zero-cost continuation across chunks.
    terminal_L: Optional[Tensor] = field(default=None, repr=False)
    terminal_Ld: Optional[Tensor] = field(default=None, repr=False)

    def _den(self) -> float:
        den = self.base_weight if self.base_weight > 0 else float(self.n_base_intervals)
        return float(den)

    @property
    def mean_Q(self) -> float:
        """Billed endpoint Q after the one common sensor-initialization frame."""
        den = self._den()
        if den <= 0:
            return float("nan")
        if self.query_cost_mode == "full_frame_equivalent":
            return float(self.billed_endpoint_query_ffe) / den
        return float(self.n_billed_endpoint_queries) / den

    @property
    def endpoint_Q(self) -> float:
        return self.mean_Q

    @property
    def probe_Q(self) -> float:
        """Residual safety-probe renders that were not promoted to endpoints."""
        den = self._den()
        if den <= 0:
            return float("nan")
        if self.query_cost_mode == "full_frame_equivalent":
            return float(self.probe_query_ffe) / den
        return float(self.n_probe_queries) / den

    @property
    def n_total_render_queries(self) -> int:
        """Raw unique renderer evaluations, including sensor initialization."""
        return int(self.n_queries) + int(self.n_probe_queries)

    @property
    def n_billed_endpoint_queries(self) -> int:
        return max(0, int(self.n_queries) - int(self.n_initialization_queries))

    @property
    def billed_endpoint_query_ffe(self) -> float:
        return max(0.0, float(self.endpoint_query_ffe) - float(self.initialization_query_ffe))

    @property
    def billed_total_query_ffe(self) -> float:
        return self.billed_endpoint_query_ffe + float(self.probe_query_ffe)

    @property
    def n_billed_total_render_queries(self) -> int:
        """Temporal queries after excluding the common initial-state render once."""
        return self.n_billed_endpoint_queries + int(self.n_probe_queries)

    @property
    def total_Q(self) -> float:
        """Formal query cost: (endpoint + residual probe renders) / base_weight."""
        den = self._den()
        if den <= 0:
            return float("nan")
        if self.query_cost_mode == "full_frame_equivalent":
            return float(self.billed_total_query_ffe) / den
        return float(self.n_billed_total_render_queries) / den

    @property
    def p95_Q(self) -> float:
        """Nearest-rank p95 of per-base endpoint queries. Not the formal gate."""
        if self.query_cost_mode == "full_frame_equivalent":
            return _nearest_rank_p95(self.base_interval_endpoint_ffe)
        return _nearest_rank_p95(self.base_interval_new_queries)

    @property
    def p95_total_Q(self) -> float:
        """Nearest-rank p95 of per-base total renderer evaluations. Formal gate."""
        if self.query_cost_mode == "full_frame_equivalent":
            return _nearest_rank_p95(self.base_interval_total_ffe)
        return _nearest_rank_p95(self.base_interval_total_queries)


def adaptive_hermite_simulate(
    render: RenderFn,
    *,
    start_time: float,
    end_time: float,
    cfg: AdaptiveConfig,
    initial_L: Optional[Tensor] = None,
    initial_Ld: Optional[Tensor] = None,
    initial_state: Optional[EventState] = None,
    visibility_change_fn: Optional[Callable[[float, float, Tensor, Tensor, Tensor, Tensor], bool]] = None,
) -> Tuple[EventBatch, EventState, AdaptiveDiagnostics]:
    """Global adaptive Hermite event simulation over [start_time, end_time].

    Queries endpoints; subdivides midpoint until accept or min_dt; Hermite on leaves.

    Pass ``initial_state`` to continue a prior segment (chunked long-seq) so the
    threshold reference and last-event times are not reset at the join.
    """
    diag = AdaptiveDiagnostics()
    diag.accept_policy = f"q999_endpoint_{cfg.midpoint_probe_mode}"
    cache: Dict[float, Tuple[Tensor, Tensor]] = {}
    endpoint_keys: set = set()
    probe_keys: set = set()

    def _charge_endpoint(key: float, t: float) -> None:
        if key in endpoint_keys:
            return
        endpoint_keys.add(key)
        if key in probe_keys:
            probe_keys.discard(key)
            diag.n_probe_queries = max(0, int(diag.n_probe_queries) - 1)
        diag.n_queries += 1
        diag.query_times.append(float(t))

    def query(t: float, *, budget: str = "endpoint") -> Tuple[Tensor, Tensor]:
        key = round(float(t), 12)
        if key not in cache:
            L, Ld = render(float(t))
            cache[key] = (L, Ld)
        if budget == "endpoint":
            _charge_endpoint(key, t)
        elif budget == "probe" and key not in endpoint_keys and key not in probe_keys:
            probe_keys.add(key)
            diag.n_probe_queries += 1
        return cache[key]

    if initial_L is not None and initial_Ld is not None:
        start_key = round(float(start_time), 12)
        cache[start_key] = (initial_L, initial_Ld)
        endpoint_keys.add(start_key)
        # do not charge query for provided initial
    else:
        query(start_time)
        diag.n_initialization_queries = 1

    L0, Ld0 = cache[round(float(start_time), 12)]
    if initial_state is not None:
        state = EventState(
            reference_signal=initial_state.reference_signal.clone(),
            last_event_time=initial_state.last_event_time.clone(),
            initialized=True,
        )
    else:
        state = EventState(
            reference_signal=L0.clone(),
            last_event_time=torch.full(L0.shape, float(start_time), dtype=torch.float64, device=L0.device),
            initialized=True,
        )
    parts: List[EventBatch] = []
    # Integer-index grid. Do not accumulate t += base_dt (that invents a ~1e-15 tail).
    i = 0
    base_dt = float(cfg.base_dt)
    end_time = float(end_time)
    start_time = float(start_time)
    while True:
        t = start_time + i * base_dt
        if t >= end_time - 1e-9:
            break
        t_nom = start_time + (i + 1) * base_dt
        if t_nom >= end_time - 1e-9:
            t1 = end_time
            weight = (end_time - t) / base_dt
            if weight < 1e-6:
                break
        else:
            t1 = t_nom
            weight = 1.0
        diag.n_base_intervals += 1
        diag.base_weight += float(weight)
        q_before = diag.n_queries
        p_before = diag.n_probe_queries
        ev, state = _refine_interval(
            query,
            state,
            t,
            t1,
            depth=0,
            cfg=cfg,
            diag=diag,
            visibility_change_fn=visibility_change_fn,
        )
        endpoint_new = int(diag.n_queries - q_before)
        probe_new = int(diag.n_probe_queries - p_before)
        diag.base_interval_new_queries.append(endpoint_new)
        diag.base_interval_probe_queries.append(probe_new)
        diag.base_interval_total_queries.append(endpoint_new + probe_new)
        if not ev.empty():
            parts.append(ev)
        i += 1

    if parts:
        out = sort_events_stable(EventBatch.concat(parts))
    else:
        device = L0.device
        out = EventBatch(
            x=torch.empty(0, dtype=torch.int32, device=device),
            y=torch.empty(0, dtype=torch.int32, device=device),
            t=torch.empty(0, dtype=torch.float64, device=device),
            p=torch.empty(0, dtype=torch.int8, device=device),
        )
    terminal = cache.get(round(float(end_time), 12))
    if terminal is not None:
        diag.terminal_L, diag.terminal_Ld = terminal
    return out, state, diag


def _refine_interval(
    query: Callable[[float], Tuple[Tensor, Tensor]],
    state: EventState,
    t0: float,
    t1: float,
    *,
    depth: int,
    cfg: AdaptiveConfig,
    diag: AdaptiveDiagnostics,
    visibility_change_fn,
) -> Tuple[EventBatch, EventState]:
    diag.max_depth = max(diag.max_depth, depth)
    h = float(t1 - t0)
    L0, Ld0 = query(t0)
    L1, Ld1 = query(t1)
    C = 0.5 * (cfg.contrast_positive + cfg.contrast_negative)
    feats = compute_interval_error_features(L0, Ld0, L1, Ld1, h, C)
    vis = False
    if cfg.visibility_aware and visibility_change_fn is not None:
        vis = bool(visibility_change_fn(t0, t1, L0, Ld0, L1, Ld1))
    accept = accept_interval(
        feats, error_ratio=cfg.error_ratio, curve_ratio=cfg.curve_ratio, visibility_change=vis
    )
    endpoint_features_accepted = bool(accept)
    can_split = h > cfg.min_dt * 1.01 and depth < cfg.max_subdivision_depth
    mode = str(getattr(cfg, "midpoint_probe_mode", "flat_only"))
    if mode not in {"off", "flat_only", "always", "split_verify"}:
        raise ValueError(f"unknown midpoint_probe_mode={mode!r}")
    flat_ratio = float(getattr(cfg, "probe_flat_ratio", 0.01))
    flat_alias = (
        float(feats["r_pred_q999"]) <= flat_ratio
        and float(feats["r_curve_q999"]) <= flat_ratio
        and float(feats.get("r_trap_q999", 0.0)) <= flat_ratio
    )
    do_probe = bool(cfg.midpoint_probe) and can_split and accept and (
        mode == "always" or (mode == "flat_only" and flat_alias)
    )
    verify_split = bool(cfg.midpoint_probe) and can_split and (not accept) and mode == "split_verify"
    if accept and can_split and cfg.midpoint_probe and not do_probe and mode in {"flat_only", "split_verify"}:
        diag.n_unprobed_accepted += 1
    if do_probe or verify_split:
        mid = 0.5 * (t0 + t1)
        Lm, _Ldm = query(mid, budget="probe")
        Hm = hermite_eval(torch.tensor(0.5, device=L0.device, dtype=L0.dtype), L0, Ld0, L1, Ld1, h)
        defect = (Lm - Hm).abs() / max(C, 1e-12)
        flat = defect.detach().float().reshape(-1)
        r_mid = float(torch.quantile(flat, 0.999).item()) if flat.numel() else 0.0
        feats["r_mid_q999"] = r_mid
        feats["r_mid_max"] = float(defect.max()) if defect.numel() else 0.0
        if verify_split:
            if r_mid <= float(cfg.error_ratio):
                accept = True
                diag.n_split_verification_accepts += 1
            else:
                diag.n_split_verification_rejects += 1
                query(mid, budget="endpoint")
        elif r_mid > float(cfg.error_ratio):
            accept = False
            diag.n_midpoint_rejects += 1
            query(mid, budget="endpoint")
    if (not accept) and can_split:
        mid = 0.5 * (t0 + t1)
        e1, s1 = _refine_interval(
            query, state, t0, mid, depth=depth + 1, cfg=cfg, diag=diag, visibility_change_fn=visibility_change_fn
        )
        e2, s2 = _refine_interval(
            query, s1, mid, t1, depth=depth + 1, cfg=cfg, diag=diag, visibility_change_fn=visibility_change_fn
        )
        parts = [e for e in (e1, e2) if not e.empty()]
        merged = sort_events_stable(EventBatch.concat(parts)) if parts else e1
        return merged, s2

    at_min = h <= cfg.min_dt * 1.01 or depth >= cfg.max_subdivision_depth
    forced = (not accept) and (not can_split)
    if forced:
        diag.n_forced_by_error += 1

    res = solve_hermite_interval(
        L0,
        Ld0,
        L1,
        Ld1,
        state,
        t0,
        t1,
        contrast_positive=cfg.contrast_positive,
        contrast_negative=cfg.contrast_negative,
        max_events_per_pixel=cfg.max_events_per_pixel,
        do_anchor=True,
    )
    if res.overflow and can_split:
        diag.overflow_splits += 1
        if cfg.record_leaves:
            mask = res.overflow_mask.detach().cpu()
            ys, xs = torch.where(mask)
            tile_size = 16
            if int(xs.numel()) > 0:
                tile_ids = torch.stack(
                    [ys // tile_size, xs // tile_size], dim=-1
                )
                n_tiles = int(torch.unique(tile_ids, dim=0).shape[0])
                bbox = [
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max()) + 1,
                    int(ys.max()) + 1,
                ]
            else:
                n_tiles = 0
                bbox = None
            image_tiles = math.ceil(int(mask.shape[0]) / tile_size) * math.ceil(
                int(mask.shape[1]) / tile_size
            )
            diag.overflow_records.append(
                {
                    "t0": float(t0),
                    "t1": float(t1),
                    "h": float(h),
                    "depth": int(depth),
                    "n_pixels": int(xs.numel()),
                    "n_tiles_16": n_tiles,
                    "tile_fraction_16": float(n_tiles) / float(max(image_tiles, 1)),
                    "bbox_xyxy": bbox,
                    "max_events_before_split": int(res.max_events_in_pixel),
                }
            )
        mid = 0.5 * (t0 + t1)
        e1, s1 = _refine_interval(
            query, state, t0, mid, depth=depth + 1, cfg=cfg, diag=diag, visibility_change_fn=visibility_change_fn
        )
        e2, s2 = _refine_interval(
            query, s1, mid, t1, depth=depth + 1, cfg=cfg, diag=diag, visibility_change_fn=visibility_change_fn
        )
        parts = [e for e in (e1, e2) if not e.empty()]
        merged = sort_events_stable(EventBatch.concat(parts)) if parts else e1
        return merged, s2

    if res.overflow and not can_split:
        # Same polynomial: emit every remaining crossing. Do not silently cap.
        res = solve_hermite_interval(
            L0,
            Ld0,
            L1,
            Ld1,
            state,
            t0,
            t1,
            contrast_positive=cfg.contrast_positive,
            contrast_negative=cfg.contrast_negative,
            max_events_per_pixel=cfg.complete_polynomial_event_cap,
            do_anchor=True,
            complete_polynomial=True,
        )
        if res.unresolved:
            diag.n_unresolved_overflow += 1
            if cfg.fail_on_unresolved:
                raise RuntimeError(
                    f"unresolved overflow on [{t0:.6g}, {t1:.6g}] h={h:.3g}: "
                    "complete_polynomial hit the per-pixel event cap; "
                    "formal run aborted before carrying a truncated EventState"
                )

    if at_min or (h <= cfg.min_dt * 1.01):
        diag.n_accepted_at_min_dt += 1
        diag.n_min_dt_hits += 1

    diag.n_accepted_intervals += 1
    diag.anchor_correction_count += int(res.anchor_correction_count)
    if cfg.record_leaves:
        if res.unresolved:
            split_reason = "unresolved_cap"
        elif forced and h <= cfg.min_dt * 1.01:
            split_reason = "forced_min_dt"
        elif forced:
            split_reason = "forced_max_depth"
        elif verify_split:
            split_reason = "split_verification_accept"
        elif do_probe:
            split_reason = "probe_passed"
        else:
            split_reason = "feature_accept"
        diag.leaves.append(
            {
                "t0": float(t0),
                "t1": float(t1),
                "h": float(h),
                "depth": int(depth),
                "split_reason": split_reason,
                "accepted_by_features": endpoint_features_accepted,
                "forced_by_error": bool(forced),
                "probed": bool(do_probe or verify_split),
                "at_min_dt": bool(h <= cfg.min_dt * 1.01),
                "overflow": bool(res.overflow),
                "unresolved": bool(res.unresolved),
                "anchor_events": int(res.anchor_correction_count),
                "n_events": int(len(res.events)),
                "r_pred_q999": float(feats["r_pred_q999"]),
                "r_curve_q999": float(feats["r_curve_q999"]),
                "r_trap_q999": float(feats["r_trap_q999"]),
                "r_pred_max": float(feats["r_pred_max"]),
                "r_curve_max": float(feats["r_curve_max"]),
                "r_trap_max": float(feats["r_trap_max"]),
                "r_mid_q999": feats.get("r_mid_q999"),
                "r_mid_max": feats.get("r_mid_max"),
            }
        )
    next_state = EventState(
        reference_signal=res.reference_signal,
        last_event_time=res.last_event_time,
        initialized=True,
    )
    return res.events, next_state


def timed_adaptive_hermite_simulate(*args, **kwargs):
    t0 = time.time()
    out = adaptive_hermite_simulate(*args, **kwargs)
    return out + (time.time() - t0,)


_PROTOCOL_KEYS = (
    "midpoint_probe",
    "midpoint_probe_mode",
    "probe_flat_ratio",
    "fail_on_unresolved",
    "overflow_detection_cap",
    "event_cap",
    "spatial_refinement",
    "tile_size",
    "max_roi_rectangles_per_query",
    "roi_full_frame_threshold",
)


def adaptive_config_from_mapping(
    ad: Dict[str, Any],
    *,
    contrast_positive: float,
    contrast_negative: float,
    strict: bool = False,
) -> AdaptiveConfig:
    """Build AdaptiveConfig from a YAML mapping.

    ``strict=True`` refuses hidden defaults for formal protocol fields.
    """
    if strict:
        missing = [k for k in _PROTOCOL_KEYS if k not in ad]
        if missing:
            raise KeyError(f"adaptive config missing explicit protocol fields: {missing}")
    overflow_detection_cap = int(ad.get("overflow_detection_cap", 16))
    event_cap = int(ad.get("event_cap", 4096))
    if overflow_detection_cap <= 0:
        raise ValueError("adaptive.overflow_detection_cap must be positive")
    if event_cap < overflow_detection_cap:
        raise ValueError(
            "adaptive.event_cap must be at least adaptive.overflow_detection_cap"
        )
    spatial_refinement = str(ad.get("spatial_refinement", "off"))
    if spatial_refinement not in {"off", "event_risk_tiles_v1"}:
        raise ValueError(f"unknown adaptive.spatial_refinement={spatial_refinement!r}")
    tile_size = int(ad.get("tile_size", 16))
    if tile_size <= 0:
        raise ValueError("adaptive.tile_size must be positive")
    max_roi_rectangles = int(ad.get("max_roi_rectangles_per_query", 4))
    if max_roi_rectangles <= 0:
        raise ValueError("adaptive.max_roi_rectangles_per_query must be positive")
    roi_full_frame_threshold = float(ad.get("roi_full_frame_threshold", 0.90))
    if not 0.0 < roi_full_frame_threshold <= 1.0:
        raise ValueError("adaptive.roi_full_frame_threshold must be in (0, 1]")
    return AdaptiveConfig(
        base_dt=float(ad["base_dt"]),
        min_dt=float(ad["min_dt"]),
        max_subdivision_depth=int(ad["max_subdivision_depth"]),
        error_ratio=float(ad["error_ratio"]),
        curve_ratio=float(ad["curve_ratio"]),
        contrast_positive=float(contrast_positive),
        contrast_negative=float(contrast_negative),
        max_events_per_pixel=overflow_detection_cap,
        complete_polynomial_event_cap=event_cap,
        spatial_refinement=spatial_refinement,
        tile_size=tile_size,
        max_roi_rectangles_per_query=max_roi_rectangles,
        roi_full_frame_threshold=roi_full_frame_threshold,
        visibility_aware=bool(ad.get("visibility_aware", False)),
        midpoint_probe=bool(ad.get("midpoint_probe", True)),
        midpoint_probe_mode=str(ad.get("midpoint_probe_mode", "flat_only")),
        probe_flat_ratio=float(ad.get("probe_flat_ratio", 0.01)),
        fail_on_unresolved=bool(ad.get("fail_on_unresolved", True)),
        record_leaves=bool(ad.get("record_leaves", False)),
    )
