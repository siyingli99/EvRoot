"""Spatially local adaptive Hermite integration for sparse event bursts.

Every base-grid endpoint is still evaluated over the full sensor.  When an
accepted Hermite interval exceeds the per-pixel crossing batch cap, finer-time
queries cover only tiles containing pixels whose coarse cubic can reach an
event threshold.  Query cost is reported as the actual rendered pixel area
divided by full sensor area.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from evroot.sensor.event_state import EventBatch, EventState, sort_events_stable
from evroot.time_models.adaptive import AdaptiveConfig, AdaptiveDiagnostics
from evroot.time_models.error_features import accept_interval, compute_interval_error_features
from evroot.time_models.hermite import (
    classify_hermite_interval,
    hermite_eval,
    solve_hermite_interval,
)


FullRenderFn = Callable[[float], Tuple[Tensor, Tensor]]
RoiRenderFn = Callable[[float, Tuple[int, int, int, int]], Tuple[Tensor, Tensor]]


def _empty_events(device: torch.device) -> EventBatch:
    return EventBatch(
        x=torch.empty(0, dtype=torch.int32, device=device),
        y=torch.empty(0, dtype=torch.int32, device=device),
        t=torch.empty(0, dtype=torch.float64, device=device),
        p=torch.empty(0, dtype=torch.int8, device=device),
    )


@dataclass
class _CacheEntry:
    L: Tensor
    Ld: Tensor
    # 0 missing, 1 residual probe, 2 endpoint
    status: Tensor


class _TileQueryCache:
    def __init__(
        self,
        render_full: FullRenderFn,
        render_roi: RoiRenderFn,
        *,
        height: int,
        width: int,
        tile_size: int,
        max_rectangles: int,
        full_frame_threshold: float,
        diag: AdaptiveDiagnostics,
    ) -> None:
        self.render_full = render_full
        self.render_roi = render_roi
        self.H = int(height)
        self.W = int(width)
        self.tile = int(tile_size)
        if self.tile <= 0:
            raise ValueError("tile_size must be positive")
        self.nty = math.ceil(self.H / self.tile)
        self.ntx = math.ceil(self.W / self.tile)
        self.max_rectangles = int(max_rectangles)
        self.full_frame_threshold = float(full_frame_threshold)
        if self.max_rectangles <= 0:
            raise ValueError("max_rectangles must be positive")
        if not 0.0 < self.full_frame_threshold <= 1.0:
            raise ValueError("full_frame_threshold must be in (0, 1]")
        self.diag = diag
        self.entries: Dict[float, _CacheEntry] = {}

    @staticmethod
    def _key(t: float) -> float:
        return round(float(t), 12)

    def _tile_area(self, ty: int, tx0: int, tx1: int) -> int:
        y0, y1 = ty * self.tile, min(self.H, (ty + 1) * self.tile)
        x0, x1 = tx0 * self.tile, min(self.W, tx1 * self.tile)
        return max(0, y1 - y0) * max(0, x1 - x0)

    @staticmethod
    def _rectangles(
        mask: Tensor, max_rectangles: int
    ) -> List[Tuple[int, int, int, int]]:
        """Pack a tile mask into at most ``max_rectangles`` bounding boxes.

        Greedy guillotine splits minimize rendered tile area.  Bounding boxes
        cap projection launches while gaps between event clusters still save
        area relative to one sensor-wide crop.
        """
        if mask.device.type != "cpu" or mask.dtype != torch.bool or mask.ndim != 2:
            raise ValueError("tile mask must be a 2-D CPU bool tensor")
        points = torch.nonzero(mask, as_tuple=False)
        if points.numel() == 0:
            return []

        def bbox(ps: Tensor) -> Tuple[int, int, int, int]:
            return (
                int(ps[:, 1].min()),
                int(ps[:, 0].min()),
                int(ps[:, 1].max()) + 1,
                int(ps[:, 0].max()) + 1,
            )

        def area(box: Tuple[int, int, int, int]) -> int:
            return (box[2] - box[0]) * (box[3] - box[1])

        groups: List[Tensor] = [points]
        while len(groups) < int(max_rectangles):
            best = None
            for gi, ps in enumerate(groups):
                if int(ps.shape[0]) <= 1:
                    continue
                parent_area = area(bbox(ps))
                for axis in (0, 1):
                    values = torch.unique(ps[:, axis], sorted=True).tolist()
                    for left_value, right_value in zip(values[:-1], values[1:]):
                        cut = (int(left_value) + int(right_value)) // 2
                        left = ps[ps[:, axis] <= cut]
                        right = ps[ps[:, axis] > cut]
                        if left.numel() == 0 or right.numel() == 0:
                            continue
                        saving = parent_area - area(bbox(left)) - area(bbox(right))
                        candidate = (saving, gi, axis, cut, left, right)
                        if best is None or candidate[:4] > best[:4]:
                            best = candidate
            if best is None or best[0] <= 0:
                break
            _, gi, _, _, left, right = best
            groups[gi : gi + 1] = [left, right]
        return sorted((bbox(ps) for ps in groups), key=lambda b: (b[1], b[0], b[3], b[2]))

    def _charge(self, area: int, budget: str, t: float, *, full: bool) -> None:
        frac = float(area) / float(self.H * self.W)
        if budget == "endpoint":
            self.diag.endpoint_query_ffe += frac
            self.diag.n_queries += 1
            self.diag.query_times.append(float(t))
        elif budget == "probe":
            self.diag.probe_query_ffe += frac
            self.diag.n_probe_queries += 1
        else:
            raise ValueError(f"unknown query budget={budget!r}")
        if full:
            self.diag.n_full_frame_renders += 1
        else:
            self.diag.n_roi_renders += 1

    def _new_entry(self, L: Tensor, Ld: Tensor, status: int) -> _CacheEntry:
        if tuple(L.shape) != (self.H, self.W) or tuple(Ld.shape) != (self.H, self.W):
            raise ValueError(
                f"full renderer returned {tuple(L.shape)}/{tuple(Ld.shape)}, "
                f"expected {(self.H, self.W)}"
            )
        return _CacheEntry(
            L=L.clone(),
            Ld=Ld.clone(),
            status=torch.full((self.nty, self.ntx), status, dtype=torch.uint8),
        )

    def seed_full(
        self,
        t: float,
        L: Tensor,
        Ld: Tensor,
        *,
        charge: bool,
    ) -> None:
        key = self._key(t)
        self.entries[key] = self._new_entry(L, Ld, 2)
        if charge:
            self._charge(self.H * self.W, "endpoint", t, full=True)

    def full(self, t: float, *, budget: str = "endpoint") -> Tuple[Tensor, Tensor]:
        key = self._key(t)
        entry = self.entries.get(key)
        if entry is not None and bool((entry.status == 2).all()):
            return entry.L, entry.Ld
        L, Ld = self.render_full(float(t))
        # A full render is an actual new evaluation even if a few tiles were
        # cached earlier; keep the earlier cost and replace the cached values.
        self.entries[key] = self._new_entry(L, Ld, 2 if budget == "endpoint" else 1)
        self._charge(self.H * self.W, budget, t, full=True)
        return L, Ld

    def _ensure_tiles(self, t: float, idx: Tensor, budget: str) -> _CacheEntry:
        if idx.numel() == 0:
            raise ValueError("cannot query an empty active-pixel set")
        key = self._key(t)
        entry = self.entries.get(key)
        if entry is None:
            # Allocate after the first ROI result so dtype/device are exact.
            entry = None

        y = torch.div(idx, self.W, rounding_mode="floor")
        x = idx.remainder(self.W)
        tile_ids = (
            torch.div(y, self.tile, rounding_mode="floor") * self.ntx
        ) + torch.div(x, self.tile, rounding_mode="floor")
        # Duplicate indexed writes of the same True value are deterministic and
        # avoid a GPU sort/unique for every recursive interval.
        desired_device = torch.zeros(
            self.nty * self.ntx, dtype=torch.bool, device=idx.device
        )
        desired_device[tile_ids] = True
        desired = desired_device.reshape(self.nty, self.ntx).detach().cpu()
        missing = desired if entry is None else desired & (entry.status == 0)
        if bool(missing.any()):
            rectangles = self._rectangles(missing, self.max_rectangles)
            rendered_area = sum(
                self._tile_area(ty, tx0, tx1)
                for tx0, ty0, tx1, ty1 in rectangles
                for ty in range(ty0, ty1)
            )
            if rendered_area >= self.full_frame_threshold * self.H * self.W:
                self.full(t, budget=budget)
                return self.entries[key]
            for tx0, ty0, tx1, ty1 in rectangles:
                roi = (
                    tx0 * self.tile,
                    ty0 * self.tile,
                    min(self.W, tx1 * self.tile),
                    min(self.H, ty1 * self.tile),
                )
                Lc, Ldc = self.render_roi(float(t), roi)
                x0, y0, x1, y1 = roi
                if tuple(Lc.shape) != (y1 - y0, x1 - x0):
                    raise ValueError(
                        f"ROI renderer returned {tuple(Lc.shape)} for roi={roi}"
                    )
                if entry is None:
                    entry = _CacheEntry(
                        L=torch.empty(self.H, self.W, device=Lc.device, dtype=Lc.dtype),
                        Ld=torch.empty(self.H, self.W, device=Ldc.device, dtype=Ldc.dtype),
                        status=torch.zeros(self.nty, self.ntx, dtype=torch.uint8),
                    )
                    self.entries[key] = entry
                entry.L[y0:y1, x0:x1] = Lc
                entry.Ld[y0:y1, x0:x1] = Ldc
                new_status = 2 if budget == "endpoint" else 1
                old = entry.status[ty0:ty1, tx0:tx1]
                entry.status[ty0:ty1, tx0:tx1] = torch.maximum(
                    old, torch.full_like(old, new_status)
                )
                self._charge((y1 - y0) * (x1 - x0), budget, t, full=False)

        assert entry is not None
        if budget == "endpoint":
            promote = desired & (entry.status == 1)
            if bool(promote.any()):
                for ty, tx in torch.nonzero(promote, as_tuple=False).tolist():
                    frac = self._tile_area(ty, tx, tx + 1) / float(self.H * self.W)
                    self.diag.probe_query_ffe -= frac
                    self.diag.endpoint_query_ffe += frac
                    entry.status[ty, tx] = 2
        return entry

    def pixels(
        self, t: float, idx: Tensor, *, budget: str = "endpoint"
    ) -> Tuple[Tensor, Tensor]:
        entry = self._ensure_tiles(t, idx, budget)
        return entry.L.reshape(-1)[idx], entry.Ld.reshape(-1)[idx]


def adaptive_tiled_hermite_simulate(
    render_full: FullRenderFn,
    render_roi: RoiRenderFn,
    *,
    start_time: float,
    end_time: float,
    cfg: AdaptiveConfig,
    initial_L: Optional[Tensor] = None,
    initial_Ld: Optional[Tensor] = None,
    initial_state: Optional[EventState] = None,
) -> Tuple[EventBatch, EventState, AdaptiveDiagnostics]:
    """Adaptive Hermite with event-risk tile refinement after overflow."""
    if cfg.spatial_refinement != "event_risk_tiles_v1":
        raise ValueError(
            "adaptive_tiled_hermite_simulate requires "
            "spatial_refinement='event_risk_tiles_v1'"
        )
    if cfg.visibility_aware:
        raise ValueError("event_risk_tiles_v1 does not yet support visibility_change_fn")

    diag = AdaptiveDiagnostics(query_cost_mode="full_frame_equivalent")
    diag.accept_policy = f"q999_endpoint_{cfg.midpoint_probe_mode}_event_risk_tiles_v1"
    start_time, end_time = float(start_time), float(end_time)
    if initial_L is None or initial_Ld is None:
        L0, Ld0 = render_full(start_time)
        diag.n_initialization_queries = 1
        diag.initialization_query_ffe = 1.0
        cache = _TileQueryCache(
            render_full,
            render_roi,
            height=int(L0.shape[0]),
            width=int(L0.shape[1]),
            tile_size=cfg.tile_size,
            max_rectangles=cfg.max_roi_rectangles_per_query,
            full_frame_threshold=cfg.roi_full_frame_threshold,
            diag=diag,
        )
        cache.seed_full(start_time, L0, Ld0, charge=True)
    else:
        L0, Ld0 = initial_L, initial_Ld
        cache = _TileQueryCache(
            render_full,
            render_roi,
            height=int(L0.shape[0]),
            width=int(L0.shape[1]),
            tile_size=cfg.tile_size,
            max_rectangles=cfg.max_roi_rectangles_per_query,
            full_frame_threshold=cfg.roi_full_frame_threshold,
            diag=diag,
        )
        cache.seed_full(start_time, L0, Ld0, charge=False)

    H, W = int(L0.shape[0]), int(L0.shape[1])
    device = L0.device
    all_idx = torch.arange(H * W, dtype=torch.long, device=device)
    if initial_state is None:
        state = EventState(
            reference_signal=L0.clone(),
            last_event_time=torch.full(
                L0.shape, start_time, dtype=torch.float64, device=device
            ),
            initialized=True,
        )
    else:
        state = EventState(
            reference_signal=initial_state.reference_signal.clone(),
            last_event_time=initial_state.last_event_time.clone(),
            initialized=True,
        )

    parts: List[EventBatch] = []

    def emit_mapped(events: EventBatch, idx: Tensor, keep: Optional[Tensor] = None) -> None:
        if events.empty():
            return
        packed = events.x.long()
        if keep is not None:
            take = keep[packed]
            if not bool(take.any()):
                return
            packed = packed[take]
            ts, ps = events.t[take], events.p[take]
        else:
            ts, ps = events.t, events.p
        glob = idx[packed]
        parts.append(
            EventBatch(
                x=glob.remainder(W).to(torch.int32),
                y=torch.div(glob, W, rounding_mode="floor").to(torch.int32),
                t=ts,
                p=ps,
            )
        )

    def refine(
        idx: Tensor,
        t0: float,
        t1: float,
        depth: int,
        endpoint_values: Optional[Tuple[Tensor, Tensor, Tensor, Tensor]] = None,
    ) -> None:
        diag.max_depth = max(diag.max_depth, int(depth))
        h = float(t1 - t0)
        if endpoint_values is None:
            La, Lda = cache.pixels(t0, idx)
            Lb, Ldb = cache.pixels(t1, idx)
        else:
            La, Lda, Lb, Ldb = endpoint_values
        C = 0.5 * (cfg.contrast_positive + cfg.contrast_negative)
        feats = compute_interval_error_features(
            La.reshape(1, -1),
            Lda.reshape(1, -1),
            Lb.reshape(1, -1),
            Ldb.reshape(1, -1),
            h,
            C,
            include_summary=False,
        )
        accept = accept_interval(
            feats, error_ratio=cfg.error_ratio, curve_ratio=cfg.curve_ratio
        )
        endpoint_features_accepted = bool(accept)
        can_split = h > cfg.min_dt * 1.01 and depth < cfg.max_subdivision_depth
        mode = str(cfg.midpoint_probe_mode)
        if mode not in {"off", "flat_only", "always", "split_verify"}:
            raise ValueError(f"unknown midpoint_probe_mode={mode!r}")
        flat_alias = (
            float(feats["r_pred_q999"]) <= float(cfg.probe_flat_ratio)
            and float(feats["r_curve_q999"]) <= float(cfg.probe_flat_ratio)
            and float(feats["r_trap_q999"]) <= float(cfg.probe_flat_ratio)
        )
        do_probe = bool(cfg.midpoint_probe) and can_split and accept and (
            mode == "always" or (mode == "flat_only" and flat_alias)
        )
        verify_split = (
            bool(cfg.midpoint_probe)
            and can_split
            and (not accept)
            and mode == "split_verify"
        )
        if accept and can_split and cfg.midpoint_probe and not do_probe and mode in {
            "flat_only",
            "split_verify",
        }:
            diag.n_unprobed_accepted += 1
        r_mid = None
        Lm = None
        Ldm = None
        if do_probe or verify_split:
            mid = 0.5 * (t0 + t1)
            Lm, Ldm = cache.pixels(mid, idx, budget="probe")
            Hm = hermite_eval(
                torch.tensor(0.5, device=La.device, dtype=La.dtype),
                La,
                Lda,
                Lb,
                Ldb,
                h,
            )
            defect = (Lm - Hm).abs() / max(C, 1e-12)
            r_mid = float(torch.quantile(defect.detach().float(), 0.999))
            if verify_split:
                if r_mid <= float(cfg.error_ratio):
                    accept = True
                    diag.n_split_verification_accepts += 1
                else:
                    diag.n_split_verification_rejects += 1
                    Lm, Ldm = cache.pixels(mid, idx, budget="endpoint")
            elif r_mid > float(cfg.error_ratio):
                accept = False
                diag.n_midpoint_rejects += 1
                Lm, Ldm = cache.pixels(mid, idx, budget="endpoint")

        if (not accept) and can_split:
            mid = 0.5 * (t0 + t1)
            if Lm is None or Ldm is None:
                Lm, Ldm = cache.pixels(mid, idx, budget="endpoint")
            refine(
                idx,
                t0,
                mid,
                depth + 1,
                (La, Lda, Lm, Ldm),
            )
            refine(
                idx,
                mid,
                t1,
                depth + 1,
                (Lm, Ldm, Lb, Ldb),
            )
            return

        forced = (not accept) and (not can_split)
        if forced:
            diag.n_forced_by_error += 1
        flat_ref = state.reference_signal.reshape(-1)
        flat_last = state.last_event_time.reshape(-1)
        local_state = EventState(
            reference_signal=flat_ref[idx].reshape(1, -1).clone(),
            last_event_time=flat_last[idx].reshape(1, -1).clone(),
            initialized=True,
        )
        local_shape = (1, -1)
        classification = classify_hermite_interval(
            La.reshape(local_shape),
            Lda.reshape(local_shape),
            Lb.reshape(local_shape),
            Ldb.reshape(local_shape),
            local_state,
            h,
            contrast_positive=cfg.contrast_positive,
            contrast_negative=cfg.contrast_negative,
            max_events_per_pixel=cfg.max_events_per_pixel,
        )
        candidates = classification.overflow_candidate_mask.reshape(-1)
        event_risk = classification.event_risk_mask.reshape(-1)
        res = None
        res_indices = None
        max_events_before_split = 0
        overflow = torch.zeros_like(candidates)
        if can_split and bool(candidates.any()):
            # The control-polygon variation is a mathematical upper bound.
            # Split conservatively without first solving and discarding every
            # parent event; exact completeness is still checked at min_dt.
            overflow = candidates
            max_events_before_split = int(
                classification.event_count_upper_bound.reshape(-1)[candidates]
                .max()
                .item()
            )

        # The Bezier control hull is a conservative certificate.  If no pixel
        # can reach its next threshold, solving scalar cubic roots and moving
        # the leaf to CPU cannot change state or emit an event.
        if not bool(overflow.any()) and bool(event_risk.any()):
            res_indices = idx[event_risk]
            solve_state = EventState(
                reference_signal=flat_ref[res_indices].reshape(1, -1).clone(),
                last_event_time=flat_last[res_indices].reshape(1, -1).clone(),
                initialized=True,
            )
            res = solve_hermite_interval(
                La[event_risk].reshape(1, -1),
                Lda[event_risk].reshape(1, -1),
                Lb[event_risk].reshape(1, -1),
                Ldb[event_risk].reshape(1, -1),
                solve_state,
                t0,
                t1,
                contrast_positive=cfg.contrast_positive,
                contrast_negative=cfg.contrast_negative,
                max_events_per_pixel=cfg.max_events_per_pixel,
                do_anchor=True,
                sort_output=False,
            )
            overflow = torch.zeros_like(candidates)
            overflow[event_risk] = res.overflow_mask.reshape(-1)
            max_events_before_split = res.max_events_in_pixel

        # A global split improves every event-producing pixel, not just the
        # capped one.  The pre-solve control-hull mask is conservative even
        # before anchor reconciliation, while the cache renders only its tiles.
        refine_mask = overflow
        if bool(overflow.any()) and can_split:
            refine_mask = event_risk
        if res is not None:
            assert res_indices is not None
            keep_solved = ~refine_mask[event_risk]
            if bool(keep_solved.any()):
                emit_mapped(res.events, res_indices, keep_solved)
                kept_indices = res_indices[keep_solved]
                flat_ref[kept_indices] = res.reference_signal.reshape(-1)[keep_solved]
                flat_last[kept_indices] = res.last_event_time.reshape(-1)[keep_solved]

        if bool(overflow.any()):
            overflow_idx = idx[overflow]
            if can_split:
                refine_idx = idx[refine_mask]
                diag.overflow_splits += 1
                if cfg.record_leaves:
                    ys = torch.div(overflow_idx, W, rounding_mode="floor")
                    xs = overflow_idx.remainder(W)
                    tile_ids = torch.stack(
                        [ys // cfg.tile_size, xs // cfg.tile_size], dim=-1
                    )
                    n_tiles = int(torch.unique(tile_ids, dim=0).shape[0])
                    image_tiles = math.ceil(H / cfg.tile_size) * math.ceil(W / cfg.tile_size)
                    diag.overflow_records.append(
                        {
                            "t0": float(t0),
                            "t1": float(t1),
                            "h": h,
                            "depth": int(depth),
                            "n_pixels": int(overflow_idx.numel()),
                            "n_refine_pixels": int(refine_idx.numel()),
                            "n_tiles_16": n_tiles,
                            "tile_fraction_16": n_tiles / float(image_tiles),
                            "bbox_xyxy": [
                                int(xs.min()),
                                int(ys.min()),
                                int(xs.max()) + 1,
                                int(ys.max()) + 1,
                            ],
                            "max_events_before_split": int(max_events_before_split),
                            "trigger": "control_polygon_variation_bound",
                        }
                    )
                mid = 0.5 * (t0 + t1)
                # Materialize exactly the tiles that become child endpoints.
                Lm_refine, Ldm_refine = cache.pixels(
                    mid, refine_idx, budget="endpoint"
                )
                refine(
                    refine_idx,
                    t0,
                    mid,
                    depth + 1,
                    (
                        La[refine_mask],
                        Lda[refine_mask],
                        Lm_refine,
                        Ldm_refine,
                    ),
                )
                refine(
                    refine_idx,
                    mid,
                    t1,
                    depth + 1,
                    (
                        Lm_refine,
                        Ldm_refine,
                        Lb[refine_mask],
                        Ldb[refine_mask],
                    ),
                )
            else:
                assert res is not None
                complete_state = EventState(
                    reference_signal=flat_ref[overflow_idx].reshape(1, -1).clone(),
                    last_event_time=flat_last[overflow_idx].reshape(1, -1).clone(),
                    initialized=True,
                )
                complete = solve_hermite_interval(
                    La[overflow].reshape(1, -1),
                    Lda[overflow].reshape(1, -1),
                    Lb[overflow].reshape(1, -1),
                    Ldb[overflow].reshape(1, -1),
                    complete_state,
                    t0,
                    t1,
                    contrast_positive=cfg.contrast_positive,
                    contrast_negative=cfg.contrast_negative,
                    max_events_per_pixel=cfg.complete_polynomial_event_cap,
                    do_anchor=True,
                    complete_polynomial=True,
                    sort_output=False,
                )
                if complete.unresolved:
                    diag.n_unresolved_overflow += 1
                    if cfg.fail_on_unresolved:
                        raise RuntimeError(
                            f"unresolved tiled overflow on [{t0:.6g}, {t1:.6g}]: "
                            "complete_polynomial hit the per-pixel event cap"
                        )
                emit_mapped(complete.events, overflow_idx)
                flat_ref[overflow_idx] = complete.reference_signal.reshape(-1)
                flat_last[overflow_idx] = complete.last_event_time.reshape(-1)

        diag.n_accepted_intervals += 1
        at_min = h <= cfg.min_dt * 1.01 or depth >= cfg.max_subdivision_depth
        if at_min:
            diag.n_accepted_at_min_dt += 1
            diag.n_min_dt_hits += 1
        if cfg.record_leaves:
            diag.leaves.append(
                {
                    "t0": float(t0),
                    "t1": float(t1),
                    "h": h,
                    "depth": int(depth),
                    "n_active_pixels": int(idx.numel()),
                    "n_overflow_pixels": int(overflow.sum()),
                    "accepted_by_features": endpoint_features_accepted,
                    "forced_by_error": bool(forced),
                    "probed": bool(do_probe or verify_split),
                    "r_mid_q999": r_mid,
                }
            )

    i = 0
    base_dt = float(cfg.base_dt)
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
            t1, weight = t_nom, 1.0
        diag.n_base_intervals += 1
        diag.base_weight += float(weight)
        raw_endpoint_before = diag.n_queries
        raw_probe_before = diag.n_probe_queries
        endpoint_ffe_before = diag.endpoint_query_ffe
        probe_ffe_before = diag.probe_query_ffe
        La_full, Lda_full = cache.full(t)
        Lb_full, Ldb_full = cache.full(t1)
        refine(
            all_idx,
            t,
            t1,
            0,
            (
                La_full.reshape(-1),
                Lda_full.reshape(-1),
                Lb_full.reshape(-1),
                Ldb_full.reshape(-1),
            ),
        )
        ep_raw = diag.n_queries - raw_endpoint_before
        probe_raw = diag.n_probe_queries - raw_probe_before
        ep_ffe = diag.endpoint_query_ffe - endpoint_ffe_before
        probe_ffe = diag.probe_query_ffe - probe_ffe_before
        diag.base_interval_new_queries.append(int(ep_raw))
        diag.base_interval_probe_queries.append(int(probe_raw))
        diag.base_interval_total_queries.append(int(ep_raw + probe_raw))
        diag.base_interval_endpoint_ffe.append(float(ep_ffe))
        diag.base_interval_probe_ffe.append(float(probe_ffe))
        diag.base_interval_total_ffe.append(float(ep_ffe + probe_ffe))
        i += 1

    out = sort_events_stable(EventBatch.concat(parts)) if parts else _empty_events(device)
    terminal = cache.full(end_time)
    diag.terminal_L, diag.terminal_Ld = terminal
    return out, state, diag
