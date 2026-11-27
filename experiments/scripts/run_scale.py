#!/usr/bin/env python3
"""Run native-resolution deployment and long-sequence scale checks.

Uses the frozen adaptive settings and the analytic fused CUDA backend.
No silent fallback. Event-risk tile refinement is billed by rendered area.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
GATE_EPS = 1e-9
FORMAL_SCALE_MODES = ("actor_only", "ego_only", "ego_actor")
FORMAL_SCALE_DURATIONS = (0.5, 5.0)

from experiments.scripts.evaluation_core import (  # noqa: E402
    _match,
    _oracle,
    _run_adaptive_hermite,
)


def _validate_frozen_adaptive(ad: Dict[str, Any]) -> Dict[str, Any]:
    """Refuse accidental gate retuning instead of silently overwriting config."""
    expected = {
        "base_dt": 5.0e-4,
        "min_dt": 3.125e-5,
        "max_subdivision_depth": 4,
        "error_ratio": 0.05,
        "curve_ratio": 0.05,
        "overflow_detection_cap": 16,
        "spatial_refinement": "event_risk_tiles_v1",
        "tile_size": 16,
        "max_roi_rectangles_per_query": 4,
        "roi_full_frame_threshold": 0.90,
    }
    mismatches = {}
    for key, value in expected.items():
        actual = ad.get(key)
        same = actual == value if isinstance(value, str) else (
            key in ad and float(actual) == float(value)
        )
        if not same:
            mismatches[key] = {"expected": value, "actual": actual}
    if mismatches:
        raise ValueError(f"frozen adaptive protocol mismatch: {mismatches}")
    if ad.get("q_billing") != "rendered_pixel_area_full_frame_equivalent":
        raise ValueError(
            "formal config must set adaptive.q_billing="
            "rendered_pixel_area_full_frame_equivalent"
        )
    if ad.get("initialization_query") != "report_separately_exclude_once_from_amortized_Q":
        raise ValueError("formal config must state the common initialization-query convention")
    return dict(ad)


def _build_scene(
    cfg,
    *,
    width,
    height,
    mode,
    start,
    duration,
    scale_scope: str = "gate_subset",
):
    import torch

    from evroot.adapters.gaussian_subset import GaussianSubset
    from evroot.adapters.gaussian_uid import GaussianUID
    from evroot.adapters.pandaset_scene import PandasetSceneAdapter

    sc = cfg["scene"]
    sub = cfg.get("subset", {})
    subset = GaussianSubset.load(
        ROOT / sub.get("real_ego_subset_dir", "data/subsets/pandaset/095") / "actor"
    )
    scene = PandasetSceneAdapter.from_checkpoint(
        ROOT / sc["checkpoint"],
        width=width,
        height=height,
        device="cpu",
        frame_dt=float(sc.get("frame_dt", 0.1)),
        actors_enabled=True,
        start_time=start,
        duration=duration,
        motion_bundle_path=ROOT / sc["motion_bundle"],
        sh_degree=int(cfg.get("appearance", {}).get("sh_degree", 3)),
        appearance_mode=str(cfg.get("appearance", {}).get("mode", "dc_only")),
    )
    if subset.metadata.get("selected_actor_id") is not None:
        scene.selected_actor_ids = [int(subset.metadata["selected_actor_id"])]

    if scale_scope == "checkpoint_full":
        if not scene.selected_actor_ids:
            raise ValueError(
                "checkpoint_full requires the frozen selected_actor_id metadata"
            )
        selected_actor = int(scene.selected_actor_ids[0])
        point_ids = scene.bank.rigid_point_ids
        if point_ids is None:
            raise ValueError("checkpoint has no RigidNodes point ids")
        actor_indices = torch.where(point_ids.view(-1) == selected_actor)[0].tolist()
        actor_uids = [
            GaussianUID("actor", str(selected_actor), int(i))
            for i in actor_indices
        ]
        subset = GaussianSubset(
            uids=actor_uids,
            metadata={
                "role": "checkpoint_full",
                "scale_scope": "checkpoint_full",
                "include_all_background": True,
                "selected_actor_id": selected_actor,
                "background_count": int(scene.bank.bg_means.shape[0]),
                "actor_count": len(actor_uids),
                "selected_count": int(scene.bank.bg_means.shape[0])
                + len(actor_uids),
                "selection_policy": (
                    "all Background checkpoint Gaussians plus all Gaussians of "
                    "the preregistered actor; no top-k or F1 reselection"
                ),
            },
        )
    elif scale_scope != "gate_subset":
        raise ValueError(f"unknown scale_scope={scale_scope!r}")

    if mode == "actor_only":
        actor_uids = [u for u in subset.uids if u.node_type == "actor"]
        scene = scene.with_subset(
            GaussianSubset(
                uids=actor_uids,
                metadata={
                    **subset.metadata,
                    "role": "actor_only",
                    "include_all_background": False,
                    "background_count": 0,
                    "actor_count": len(actor_uids),
                    "selected_count": len(actor_uids),
                },
            )
        ).with_counterfactual(freeze_camera_at=start, freeze_actors_at=None)
    elif mode == "ego_only":
        # Camera moves; actors are frozen at the window start.
        scene = scene.with_subset(subset).with_counterfactual(
            freeze_camera_at=None, freeze_actors_at=start
        )
    elif mode == "static":
        scene = scene.with_subset(subset).with_counterfactual(
            freeze_camera_at=start, freeze_actors_at=start
        )
    elif mode in ("ego", "ego_actor"):
        # Full motion (legacy ego_actor); "ego" alias keeps background+actor subset.
        scene = scene.with_subset(subset)
    else:
        raise ValueError(f"unknown mode={mode}")
    return scene


def _scene_gaussian_counts(scene) -> Dict[str, Any]:
    """Describe the actual scene scope without calling a subset fraction 'full'."""
    subset = getattr(scene, "subset", None)
    metadata = dict(getattr(subset, "metadata", {}) or {})
    uids = list(getattr(subset, "uids", []) or [])
    include_all_background = bool(metadata.get("include_all_background", False))
    if include_all_background:
        background = int(metadata.get("background_count", 0))
    else:
        background = sum(1 for uid in uids if uid.node_type == "background")
    actor = int(
        metadata.get(
            "actor_count",
            sum(1 for uid in uids if uid.node_type == "actor"),
        )
    )
    total = int(metadata.get("selected_count", background + actor))
    if total != background + actor:
        raise ValueError(
            "scene subset metadata has inconsistent Gaussian counts: "
            f"background={background}, actor={actor}, selected_count={total}"
        )
    scope = str(metadata.get("scale_scope", "gate_subset"))
    return {
        "scale_scope": scope,
        "include_all_background": include_all_background,
        "background_gaussians": background,
        "actor_gaussians": actor,
        "total_gaussians": total,
        "selection_policy": metadata.get("selection_policy"),
    }


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _load_gate_report(path: Optional[Path], *, kind: str) -> Dict[str, Any]:
    """Load a prerequisite gate and preserve a compact, auditable reference."""
    result: Dict[str, Any] = {
        "kind": kind,
        "path": None if path is None else str(path),
        "exists": False,
        "valid": False,
    }
    if path is None or not path.is_file():
        result["error"] = "report_missing"
        return result
    payload = json.loads(path.read_text())
    result["exists"] = True
    result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if kind == "runtime":
        samples = payload.get("samples") or []
        protocol = payload.get("protocol") or {}
        checks = {
            "overall_pass": payload.get("overall_pass") is True,
            "at_least_three_samples": len(samples) >= 3,
            "compute_only": str(protocol.get("timed_region", "")).startswith(
                "compute only"
            ),
            "warmup_excluded": protocol.get("warmup_excluded") is True,
            "interleaved_order": protocol.get("interleaved_order") is True,
            "median_aggregate": protocol.get("aggregate")
            == "median of steady-state wall-clock samples",
        }
        result["summary"] = {
            "runtime_ratio": payload.get("runtime_ratio"),
            "runtime_pass": payload.get("runtime_pass"),
            "quality_pass": payload.get("quality_pass"),
            "budget_pass": payload.get("budget_pass"),
            "overall_pass": payload.get("overall_pass"),
            "n_samples": len(samples),
        }
    elif kind == "correctness":
        gate = payload.get("gate") or {}
        checks = {
            "correctness_pass": payload.get("correctness_pass") is True,
            "three_scenes": int(payload.get("n_scenes_requested", 0)) >= 3,
            "twelve_windows": int(payload.get("n_windows_total", 0)) >= 12,
            "all_windows_pass": gate.get("all_windows_pass") is True,
            "no_oom": gate.get("no_oom") is True,
            "macro_f1": float(payload.get("macro_f1", 0.0)) >= 0.90,
            "worst_f1": float(payload.get("worst_f1", 0.0)) >= 0.80,
            "mean_total_Q": float(payload.get("mean_total_Q", float("inf")))
            <= 4.0 + GATE_EPS,
        }
        result["summary"] = {
            key: payload.get(key)
            for key in (
                "n_scenes_requested",
                "n_windows_total",
                "macro_f1",
                "worst_f1",
                "mean_total_Q",
                "worst_p95_total_Q",
                "correctness_pass",
            )
        }
    else:
        raise ValueError(f"unknown gate report kind={kind!r}")
    result["checks"] = checks
    result["valid"] = all(checks.values())
    return result


def _production_scale_decision(
    cases: List[Dict[str, Any]],
    *,
    runtime_gate: Dict[str, Any],
    correctness_gate: Dict[str, Any],
    native_width: int,
    native_height: int,
) -> Dict[str, Any]:
    """Require the complete native/checkpoint matrix before declaring Full Go."""
    required = [
        {"mode": mode, "duration": duration}
        for mode in FORMAL_SCALE_MODES
        for duration in FORMAL_SCALE_DURATIONS
    ]
    missing = []
    duplicates = []
    failed = []
    matched = []
    for requirement in required:
        rows = [
            row
            for row in cases
            if row.get("phase") == "full_scale"
            and row.get("mode") == requirement["mode"]
            and math.isclose(
                float(row.get("duration", -1.0)),
                requirement["duration"],
                abs_tol=1e-12,
            )
            and row.get("scale_scope") == "checkpoint_full"
            and row.get("resolution") == "native"
            and int(row.get("width", -1)) == int(native_width)
            and int(row.get("height", -1)) == int(native_height)
        ]
        key = f"{requirement['mode']}:{requirement['duration']}s"
        if not rows:
            missing.append(key)
            continue
        if len(rows) > 1:
            duplicates.append(key)
            continue
        row = rows[0]
        matched.append(key)
        gaussian_counts_ok = bool(
            int(row.get("actor_gaussians", 0)) > 0
            and int(row.get("total_gaussians", 0))
            == int(row.get("background_gaussians", 0))
            + int(row.get("actor_gaussians", 0))
            and (
                requirement["mode"] == "actor_only"
                or int(row.get("background_gaussians", 0)) > 0
            )
        )
        case_ok = bool(
            row.get("pass") is True
            and row.get("pass_long") is True
            and row.get("scope_complete") is True
            and row.get("oom") is False
            and gaussian_counts_ok
            and (row.get("merged_sanity") or {}).get("ok") is True
        )
        if not case_ok:
            failed.append(key)
    passed = bool(
        not missing
        and not duplicates
        and not failed
        and runtime_gate.get("valid") is True
        and correctness_gate.get("valid") is True
    )
    return {
        "required_matrix": required,
        "matched": matched,
        "missing": missing,
        "duplicates": duplicates,
        "failed": failed,
        "runtime_gate_valid": runtime_gate.get("valid") is True,
        "correctness_gate_valid": correctness_gate.get("valid") is True,
        "production_scale_pass": passed,
    }


def _vram_mb() -> Optional[float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        torch.cuda.synchronize()
        return float(torch.cuda.max_memory_allocated() / (1024**2))
    except Exception:
        return None


def _reset_vram():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _event_sanity(
    pred,
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    t_start: Optional[float] = None,
    t_end: Optional[float] = None,
    native_timestamp_resolution_s: Optional[float] = None,
    native_timestamp_origin_s: float = 0.,
) -> Dict[str, Any]:
    import torch

    t = pred.t
    tick=native_timestamp_resolution_s
    if tick is not None and (not math.isfinite(tick) or tick<=0 or not math.isfinite(native_timestamp_origin_s)):
        raise ValueError('Native timestamp tick and origin must be finite, with positive tick')
    empty = {
        "ok": True,
        "n": 0,
        "monotonic": True,
        "finite": True,
        "exact_dup_events": 0,
        "native_timestamp_resolution_s": tick,
        "native_timestamp_grid_valid": True if tick is not None else None,
        "native_multiplicity_preserved": False,
        "polarity_ok": True,
        "xy_nonneg": True,
        "x_in_range": True,
        "y_in_range": True,
        "t_in_range": True,
        "notes": [],
    }
    if t.numel() == 0:
        return empty
    finite = bool(torch.isfinite(t).all().item()) and bool(torch.isfinite(pred.x.float()).all().item())
    mono = bool((t[1:] >= t[:-1]).all().item()) if t.numel() > 1 else True
    # Exact duplicate (x,y,t,p) — use full float64 bits via view, not ns quantization
    t_bits = t.contiguous().view(torch.int64)
    keys = torch.stack([pred.x.long(), pred.y.long(), t_bits, pred.p.long()], dim=-1)
    uniq = torch.unique(keys, dim=0)
    exact_dup = int(keys.shape[0] - uniq.shape[0])
    tick_valid=False
    if tick is not None:
        relative=t.double()-native_timestamp_origin_s
        grid_error=(relative-torch.round(relative/tick)*tick).abs()
        roundoff=max(1e-12,float(t.double().abs().max())*torch.finfo(torch.float64).eps*8)
        tick_valid=bool((grid_error<=roundoff).all())
    pol_ok = bool(((pred.p == 1) | (pred.p == -1)).all().item())
    x = pred.x.long()
    y = pred.y.long()
    xy_ok = bool((x >= 0).all().item() and (y >= 0).all().item())
    x_ok = xy_ok if width is None else bool((x >= 0).all().item() and (x < int(width)).all().item())
    y_ok = xy_ok if height is None else bool((y >= 0).all().item() and (y < int(height)).all().item())
    t_ok = True
    if t_start is not None:
        t_ok = t_ok and bool((t >= float(t_start) - 1e-9).all().item())
    if t_end is not None:
        t_ok = t_ok and bool((t <= float(t_end) + 1e-9).all().item())
    notes = []
    ok = True
    if not finite:
        ok = False
        notes.append("non_finite")
    if not mono:
        ok = False
        notes.append("non_monotonic")
    if exact_dup > 0 and not tick_valid:
        ok = False
        notes.append(f"exact_dup_events={exact_dup}")
    elif exact_dup>0:
        notes.append(f'native_quantized_multiplicity={exact_dup}; preserved without deduplication or jitter')
    if tick is not None and not tick_valid:
        ok=False;notes.append('native_timestamp_grid_mismatch')
    if not pol_ok:
        ok = False
        notes.append("bad_polarity")
    if not x_ok:
        ok = False
        notes.append("x_out_of_range")
    if not y_ok:
        ok = False
        notes.append("y_out_of_range")
    if not t_ok:
        ok = False
        notes.append("t_out_of_range")
    return {
        "ok": ok,
        "n": int(t.numel()),
        "monotonic": mono,
        "finite": finite,
        "exact_dup_events": exact_dup,
        "native_timestamp_resolution_s": tick,
        "native_timestamp_grid_valid": tick_valid if tick is not None else None,
        "native_multiplicity_preserved": exact_dup>0 and tick_valid,
        "polarity_ok": pol_ok,
        "xy_nonneg": xy_ok,
        "x_in_range": x_ok,
        "y_in_range": y_ok,
        "t_in_range": t_ok,
        "notes": notes,
    }



def _leaf_q_stats(diag) -> Dict[str, float]:
    """Report formal FFE area cost plus raw renderer-call diagnostics."""
    mean_q = float(diag.mean_Q)
    frac_min = float(diag.n_min_dt_hits) / float(max(diag.n_accepted_intervals, 1))
    cost_mode = str(getattr(diag, "query_cost_mode", "full_frame_calls"))
    if cost_mode == "full_frame_equivalent":
        q_note = (
            "formal cost is actual rendered pixel area in full-frame equivalents; "
            "one common full-frame sensor initialization is excluded; endpoint and "
            "residual probe areas are explanatory splits; raw render calls are also reported"
        )
    else:
        q_note = (
            "formal cost excludes the one common sensor-initialization render: "
            "total_Q=(billed_endpoint_queries+residual_probe_queries)/base_weight; "
            "mean_Q/endpoint_Q and probe_Q are explanatory splits; "
            "p95_total_Q is nearest-rank of per-base total renderer evaluations"
        )
    return {
        "query_reference_dt": float(getattr(diag,'query_reference_dt',5e-4)),
        "query_ffe_by_time_bin": list(getattr(diag,'query_ffe_by_time_bin',[])),
        "mean_Q": mean_q,
        "endpoint_Q": float(getattr(diag, "endpoint_Q", mean_q)),
        "probe_Q": float(getattr(diag, "probe_Q", float("nan"))),
        "total_Q": float(getattr(diag, "total_Q", float("nan"))),
        "p95_Q": float(getattr(diag, "p95_Q", float("nan"))),
        "p95_endpoint_Q": float(getattr(diag, "p95_Q", float("nan"))),
        "p95_total_Q": float(getattr(diag, "p95_total_Q", float("nan"))),
        "n_queries": int(diag.n_queries),
        "n_initialization_queries": int(getattr(diag, "n_initialization_queries", 0)),
        "n_billed_endpoint_queries": int(
            getattr(diag, "n_billed_endpoint_queries", diag.n_queries)
        ),
        "n_probe_queries": int(getattr(diag, "n_probe_queries", 0)),
        "query_cost_mode": cost_mode,
        "endpoint_query_ffe": float(getattr(diag, "endpoint_query_ffe", 0.0)),
        "probe_query_ffe": float(getattr(diag, "probe_query_ffe", 0.0)),
        "initialization_query_ffe": float(
            getattr(diag, "initialization_query_ffe", 0.0)
        ),
        "billed_endpoint_query_ffe": float(
            getattr(diag, "billed_endpoint_query_ffe", 0.0)
        ),
        "billed_total_query_ffe": float(
            getattr(diag, "billed_total_query_ffe", 0.0)
        ),
        "n_full_frame_renders": int(getattr(diag, "n_full_frame_renders", 0)),
        "n_roi_renders": int(getattr(diag, "n_roi_renders", 0)),
        "n_total_render_queries": int(getattr(diag, "n_total_render_queries", diag.n_queries)),
        "n_billed_total_render_queries": int(
            getattr(diag, "n_billed_total_render_queries", diag.n_queries)
        ),
        "n_midpoint_rejects": int(getattr(diag, "n_midpoint_rejects", 0)),
        "n_split_verification_accepts": int(
            getattr(diag, "n_split_verification_accepts", 0)
        ),
        "n_split_verification_rejects": int(
            getattr(diag, "n_split_verification_rejects", 0)
        ),
        "n_base_intervals": int(diag.n_base_intervals),
        "base_weight": float(getattr(diag, "base_weight", diag.n_base_intervals)),
        "n_min_dt_hits": int(diag.n_min_dt_hits),
        "n_accepted_at_min_dt": int(getattr(diag, "n_accepted_at_min_dt", 0)),
        "n_forced_by_error": int(getattr(diag, "n_forced_by_error", 0)),
        "n_unresolved_overflow": int(getattr(diag, "n_unresolved_overflow", 0)),
        "overflow_splits": int(getattr(diag, "overflow_splits", 0)),
        "n_unprobed_accepted": int(getattr(diag, "n_unprobed_accepted", 0)),
        "anchor_correction_count": int(getattr(diag, "anchor_correction_count", 0)),
        "fraction_min_dt": frac_min,
        "max_depth": int(diag.max_depth),
        "base_interval_endpoint_queries": [int(v) for v in getattr(diag, "base_interval_new_queries", [])],
        "base_interval_probe_queries": [int(v) for v in getattr(diag, "base_interval_probe_queries", [])],
        "base_interval_total_queries": [int(v) for v in getattr(diag, "base_interval_total_queries", [])],
        "base_interval_endpoint_ffe": [
            float(v) for v in getattr(diag, "base_interval_endpoint_ffe", [])
        ],
        "base_interval_probe_ffe": [
            float(v) for v in getattr(diag, "base_interval_probe_ffe", [])
        ],
        "base_interval_total_ffe": [
            float(v) for v in getattr(diag, "base_interval_total_ffe", [])
        ],
        "q_note": q_note,
    }


def _save_event_batch(path: Path, events, *, start: float, end: float) -> str:
    """Persist an EventBatch in a portable, compressed audit artifact."""
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        x=events.x.detach().cpu().numpy(),
        y=events.y.detach().cpu().numpy(),
        t=events.t.detach().cpu().numpy(),
        p=events.p.detach().cpu().numpy(),
        start_time=np.asarray(float(start), dtype=np.float64),
        end_time=np.asarray(float(end), dtype=np.float64),
    )
    return str(path)


def _load_event_batch(path: Path):
    """Load an event checkpoint written by :func:`_save_event_batch`."""
    import numpy as np
    import torch

    from evroot.sensor.event_state import EventBatch

    with np.load(path) as saved:
        return EventBatch(
            x=torch.from_numpy(saved["x"].copy()),
            y=torch.from_numpy(saved["y"].copy()),
            t=torch.from_numpy(saved["t"].copy()),
            p=torch.from_numpy(saved["p"].copy()),
        )


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def eval_adaptive_vs_oracle(
    scene,
    start,
    end,
    cfg_ad,
    backend,
    near,
    eps,
    Cp,
    Cn,
    dt_ref,
    W,
    H,
    *,
    artifact_dir: Optional[Path] = None,
):
    _reset_vram()
    pred, rt, diag = _run_adaptive_hermite(scene, start, end, cfg_ad, backend, near, eps, Cp, Cn)
    oracle = _oracle(scene, start, end, dt_ref, W, H, Cp, Cn, eps, near)
    m = _match(pred, oracle, dt_ref)
    sanity = _event_sanity(pred, width=W, height=H, t_start=start, t_end=end)
    artifacts = None
    if artifact_dir is not None:
        artifacts = {
            "pred_events": _save_event_batch(
                artifact_dir / "pred_events.npz", pred, start=start, end=end
            ),
            "oracle_events": _save_event_batch(
                artifact_dir / "oracle_events.npz", oracle, start=start, end=end
            ),
        }
    return {
        "method": "adaptive_hermite",
        "f1": m["f1"],
        "count_err": m["event_count_relative_error"],
        "polarity": m["polarity_accuracy"],
        "ts_p50": m["timestamp_median"],
        "ts_p95": m["timestamp_p95"],
        "runtime_s": rt,
        "vram_mb": _vram_mb(),
        "sanity": sanity,
        "q": _leaf_q_stats(diag),
        "n_pred": int(pred.t.numel()),
        "n_ref": m.get("n_ref"),
        "artifacts": artifacts,
    }


def long_seq_chunked(
    scene_factory,
    *,
    width: int,
    height: int,
    start: float,
    duration: float,
    chunk: float,
    cfg_ad,
    backend,
    near,
    eps,
    Cp,
    Cn,
    event_artifact_path: Optional[Path] = None,
    progress_path: Optional[Path] = None,
    resume_progress: bool = False,
    progress_signature: Optional[Dict[str, Any]] = None,
    mean_q_max: float = 4.0,
    p95_q_max: float = 8.0,
) -> Dict[str, Any]:
    """Run one loaded scene in chunks; audit state continuity across joins."""
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    from evroot.sensor.event_state import EventBatch, EventState, sort_events_stable
    from evroot.time_models.adaptive import adaptive_config_from_mapping, adaptive_hermite_simulate
    from evroot.time_models.tiled_adaptive import adaptive_tiled_hermite_simulate

    import numpy as np
    import torch

    parts = []
    event_paths: List[Path] = []
    W, H = int(width), int(height)
    t = float(start)
    end = float(start + duration)
    vram_peak = 0.0
    chunk_meta = []
    carry_state = None
    carry_L = None
    carry_Ld = None
    billed_query_cost = 0.0
    base_weight = 0.0
    per_base_total_cost: List[float] = []
    endpoint_queries = 0
    initialization_queries = 0
    probe_queries = 0
    method_wall_s = 0.0
    wall_started = time.perf_counter()
    prior_wall_s = 0.0
    resumed_chunks = 0
    acfg = adaptive_config_from_mapping(
        cfg_ad, contrast_positive=Cp, contrast_negative=Cn, strict="fail_on_unresolved" in cfg_ad
    )
    scene = scene_factory(start, duration)
    gaussian_counts = _scene_gaussian_counts(scene)
    render_session = SceneTangentRenderSession(
        scene,
        backend=backend,
        near_plane=near,
        luminance_epsilon=eps,
        require_cuda=True,
    )
    resume_signature = progress_signature or {
        "width": W,
        "height": H,
        "start": start,
        "duration": duration,
        "chunk": chunk,
        "backend": backend,
    }
    saved_progress = (
        json.loads(progress_path.read_text())
        if resume_progress
        and progress_path is not None
        and progress_path.is_file()
        else None
    )
    if saved_progress is not None and int(saved_progress.get("chunks_done", 0)) > 0:
        progress = saved_progress
        if progress.get("signature") != resume_signature:
            raise RuntimeError(
                "partial scale checkpoint signature does not match this run; "
                "use --no-resume to restart the cell"
            )
        checkpoint_value = progress.get("state_checkpoint")
        checkpoint_path = Path(checkpoint_value) if checkpoint_value else None
        if checkpoint_path is None or not checkpoint_path.is_file():
            raise RuntimeError("partial scale progress has no valid state checkpoint")
        with np.load(checkpoint_path) as saved:
            t = float(saved["next_t"])
            carry_state = EventState(
                reference_signal=torch.from_numpy(
                    saved["reference_signal"].copy()
                ),
                last_event_time=torch.from_numpy(
                    saved["last_event_time"].copy()
                ),
                initialized=bool(saved["state_initialized"].item()),
            )
            carry_L = torch.from_numpy(saved["carry_L"].copy())
            carry_Ld = torch.from_numpy(saved["carry_Ld"].copy())
            billed_query_cost = float(saved["billed_query_cost"])
            base_weight = float(saved["base_weight"])
            per_base_total_cost = saved["per_base_total_cost"].tolist()
            endpoint_queries = int(saved["endpoint_queries"])
            initialization_queries = int(saved["initialization_queries"])
            probe_queries = int(saved["probe_queries"])
            method_wall_s = float(saved["method_wall_s"])
            vram_peak = float(saved["vram_peak"])
            prior_wall_s = float(saved["wall_s"])
        chunk_meta = list(progress.get("chunks") or [])
        resumed_chunks = len(chunk_meta)
        event_paths = [Path(item) for item in progress.get("event_chunks") or []]
        if len(event_paths) != len(chunk_meta):
            raise RuntimeError("partial scale progress has mismatched chunk artifacts")
        for event_path in event_paths:
            if not event_path.is_file():
                raise RuntimeError(f"missing chunk event artifact: {event_path}")
            parts.append(_load_event_batch(event_path))
        if not math.isclose(t, float(progress.get("next_t", t)), abs_tol=1e-12):
            raise RuntimeError("partial scale state and JSON disagree on next_t")
        print(
            f"[scale] resumed {len(chunk_meta)} chunks at t={t:.6f}",
            flush=True,
        )
    elif progress_path is not None:
        _write_json_atomic(
            progress_path,
            {
                "signature": resume_signature,
                "chunks_done": 0,
                "next_t": t,
                "event_chunks": [],
                "chunks": [],
            },
        )
    while t < end - 1e-15:
        t1 = min(t + chunk, end)
        chunk_started = time.perf_counter()
        had_initial_state = carry_state is not None

        def render(tt: float, roi=None):
            out = render_session(tt, roi)
            return (
                out.log_luminance.detach().cpu(),
                out.dlog_luminance_dt.detach().cpu(),
            )

        _reset_vram()
        common = dict(
            start_time=t,
            end_time=t1,
            cfg=acfg,
            initial_L=carry_L,
            initial_Ld=carry_Ld,
            initial_state=carry_state,
        )
        if acfg.spatial_refinement == "event_risk_tiles_v1":
            pred, state, diag = adaptive_tiled_hermite_simulate(
                lambda tt: render(tt),
                lambda tt, roi: render(tt, roi),
                **common,
            )
        elif acfg.spatial_refinement == "off":
            pred, state, diag = adaptive_hermite_simulate(render, **common)
        else:
            raise ValueError(f"unknown spatial_refinement={acfg.spatial_refinement!r}")
        chunk_wall_s = time.perf_counter() - chunk_started
        method_wall_s += chunk_wall_s
        carry_state = state
        carry_L = diag.terminal_L
        carry_Ld = diag.terminal_Ld
        if carry_L is None or carry_Ld is None:
            raise RuntimeError(f"adaptive continuation missing terminal endpoint at t={t1}")
        vm = _vram_mb() or 0.0
        vram_peak = max(vram_peak, vm)
        sanity = _event_sanity(pred, width=W, height=H, t_start=t, t_end=t1)
        if diag.query_cost_mode == "full_frame_equivalent":
            billed_query_cost += float(diag.billed_total_query_ffe)
            per_base_total_cost.extend(float(v) for v in diag.base_interval_total_ffe)
        else:
            billed_query_cost += float(diag.n_billed_total_render_queries)
            per_base_total_cost.extend(float(v) for v in diag.base_interval_total_queries)
        base_weight += float(diag.base_weight)
        endpoint_queries += int(diag.n_queries)
        initialization_queries += int(diag.n_initialization_queries)
        probe_queries += int(diag.n_probe_queries)
        if not pred.empty():
            parts.append(pred)
        chunk_meta.append(
            {
                "t0": t,
                "t1": t1,
                "n": int(pred.t.numel()),
                "mean_Q": diag.mean_Q,
                "total_Q": diag.total_Q,
                "p95_total_Q": diag.p95_total_Q,
                "n_min_dt_hits": diag.n_min_dt_hits,
                "n_unresolved_overflow": diag.n_unresolved_overflow,
                "sanity": sanity,
                "vram_mb": vm,
                "chunk_wall_s": chunk_wall_s,
                "event_state_carried_in": had_initial_state,
            }
        )
        if progress_path is not None:
            chunk_index = len(chunk_meta) - 1
            chunk_event_path = (
                progress_path.parent
                / "chunk_events"
                / f"chunk_{chunk_index:05d}.npz"
            )
            _save_event_batch(chunk_event_path, pred, start=t, end=t1)
            event_paths.append(chunk_event_path)
            state_path = (
                progress_path.parent
                / "state_checkpoints"
                / f"state_{len(chunk_meta):05d}.npz"
            )
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_temporary = state_path.with_suffix(".npz.tmp")
            accumulated_wall_s = (
                prior_wall_s + time.perf_counter() - wall_started
            )
            with state_temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    next_t=np.asarray(t1, dtype=np.float64),
                    reference_signal=carry_state.reference_signal.detach()
                    .cpu()
                    .numpy(),
                    last_event_time=carry_state.last_event_time.detach()
                    .cpu()
                    .numpy(),
                    state_initialized=np.asarray(
                        carry_state.initialized, dtype=np.bool_
                    ),
                    carry_L=carry_L.detach().cpu().numpy(),
                    carry_Ld=carry_Ld.detach().cpu().numpy(),
                    billed_query_cost=np.asarray(
                        billed_query_cost, dtype=np.float64
                    ),
                    base_weight=np.asarray(base_weight, dtype=np.float64),
                    per_base_total_cost=np.asarray(
                        per_base_total_cost, dtype=np.float64
                    ),
                    endpoint_queries=np.asarray(endpoint_queries, dtype=np.int64),
                    initialization_queries=np.asarray(
                        initialization_queries, dtype=np.int64
                    ),
                    probe_queries=np.asarray(probe_queries, dtype=np.int64),
                    method_wall_s=np.asarray(method_wall_s, dtype=np.float64),
                    vram_peak=np.asarray(vram_peak, dtype=np.float64),
                    wall_s=np.asarray(accumulated_wall_s, dtype=np.float64),
                )
            state_temporary.replace(state_path)
            _write_json_atomic(
                progress_path,
                {
                    "signature": resume_signature,
                    "chunks_done": len(chunk_meta),
                    "next_t": t1,
                    "state_checkpoint": str(state_path.resolve()),
                    "event_chunks": [str(path.resolve()) for path in event_paths],
                    "chunks": chunk_meta,
                },
            )
        t = t1
    merged = sort_events_stable(EventBatch.concat(parts))
    sanity = _event_sanity(merged, width=W, height=H, t_start=start, t_end=end)
    event_artifact = None
    if event_artifact_path is not None:
        event_artifact = _save_event_batch(
            event_artifact_path, merged, start=start, end=end
        )
    total_q = billed_query_cost / base_weight if base_weight > 0 else float("nan")
    ordered_q = sorted(per_base_total_cost)
    p95_total_q = (
        float(ordered_q[min(len(ordered_q) - 1, math.ceil(0.95 * len(ordered_q)) - 1)])
        if ordered_q
        else float("nan")
    )
    return {
        "duration": duration,
        "chunk": chunk,
        **gaussian_counts,
        "wall_s": prior_wall_s + time.perf_counter() - wall_started,
        "method_wall_s": method_wall_s,
        "vram_peak_mb": vram_peak,
        "n_chunks": len(chunk_meta),
        "resumed_chunks": resumed_chunks,
        "event_count": int(merged.t.numel()),
        "event_rate_hz": float(merged.t.numel()) / float(duration),
        "endpoint_queries": endpoint_queries,
        "initialization_queries": initialization_queries,
        "probe_queries": probe_queries,
        "base_weight": base_weight,
        "total_Q": total_q,
        "p95_total_Q": p95_total_q,
        "q_note": "one common initialization render excluded; exact EventState and terminal endpoint carried",
        "scene_load_once": True,
        "event_artifact": event_artifact,
        "chunks": chunk_meta,
        "merged_sanity": sanity,
        "pass_long": bool(sanity.get("ok", False))
        and total_q <= float(mean_q_max) + GATE_EPS
        and p95_total_q <= float(p95_q_max) + GATE_EPS
        and all(int(c.get("n_unresolved_overflow", 0)) == 0 for c in chunk_meta),
    }



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/method.yaml",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs/scale",
    )
    ap.add_argument("--backend", default="analytic_fused_cuda")
    ap.add_argument(
        "--profile",
        choices=["preflight", "full", "critical"],
        default="preflight",
        help=(
            "preflight: native/checkpoint-full one-base-interval smoke; "
            "full: formal 0.5s and 5s matrix; critical is a compatibility alias "
            "for preflight"
        ),
    )
    ap.add_argument("--smoke-duration", type=float, default=5.0e-4)
    ap.add_argument("--chunk", type=float, default=0.1)
    ap.add_argument(
        "--runtime-report",
        type=Path,
        default=ROOT
        / "results/validation/runtime.json",
    )
    ap.add_argument(
        "--correctness-report",
        type=Path,
        default=ROOT
        / "results/validation/correctness.json",
    )
    ap.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse a completed per-case result only when its source commit matches HEAD.",
    )
    ap.add_argument(
        "--save-events",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = ap.parse_args()
    if args.smoke_duration <= 0.0:
        raise ValueError("smoke duration must be positive")
    if args.chunk <= 0.0:
        raise ValueError("chunk must be positive")
    profile = "preflight" if args.profile == "critical" else args.profile

    cfg = yaml.safe_load(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)

    from evroot.renderer.backend_registry import (
        assert_formal_backend,
        make_run_metadata,
        render_backend_key,
    )

    assert_formal_backend(args.backend, cfg["renderer_backend"]["name"])
    backend = render_backend_key(args.backend)
    protocol_version = str(cfg.get("gate", {}).get("protocol_version", "1"))
    make_run_metadata(
        args.backend,
        version=protocol_version.removeprefix("v"),
        fallback_used=False,
        require_clean=True,
        protocol_version=protocol_version,
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
    ).write_json(args.out / "backend_run_metadata.json")

    adaptive = _validate_frozen_adaptive(dict(cfg["adaptive"]))
    width = int(cfg["event_camera"]["width"])
    height = int(cfg["event_camera"]["height"])
    start = float(cfg["scene"]["start_time"]) + 0.02
    cp = float(cfg["event_camera"]["contrast_positive"])
    cn = float(cfg["event_camera"]["contrast_negative"])
    eps = float(cfg["event_camera"]["luminance_epsilon"])
    near = float(cfg["scene"].get("near_plane", 0.1))
    pass_rules = cfg.get("pass_rules", {})
    mean_q_max = float(pass_rules.get("mean_Q_max", 4.0))
    p95_q_max = float(pass_rules.get("p95_Q_max", 8.0))
    source_commit = _git_head()
    runtime_gate = _load_gate_report(args.runtime_report, kind="runtime")
    correctness_gate = _load_gate_report(
        args.correctness_report, kind="correctness"
    )
    rows: List[Dict[str, Any]] = []

    def run_case(mode: str, duration: float, phase: str) -> Dict[str, Any]:
        label = f"{phase}_{mode}_{str(duration).replace('.', 'p')}s"
        case_dir = args.out / "cases" / label
        result_path = case_dir / "result.json"
        if args.resume and profile == "full" and result_path.is_file():
            previous = json.loads(result_path.read_text())
            if (
                previous.get("source_commit") == source_commit
                and previous.get("mode") == mode
                and math.isclose(
                    float(previous.get("duration", -1.0)), duration, abs_tol=1e-12
                )
                and previous.get("scale_scope") == "checkpoint_full"
                and previous.get("resolution") == "native"
                and previous.get("pass") is True
            ):
                previous["resumed"] = True
                rows.append(previous)
                print(f"[scale] resume {label} pass={previous.get('pass')}", flush=True)
                return previous

        case_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[scale] {label} mode={mode} duration={duration}s "
            f"scope=checkpoint_full resolution=native {width}x{height}",
            flush=True,
        )
        base = {
            "label": label,
            "phase": phase,
            "mode": mode,
            "duration": duration,
            "scale_scope": "checkpoint_full",
            "resolution": "native",
            "width": width,
            "height": height,
            "source_commit": source_commit,
            "backend": backend,
            "dense_oracle_evaluated": False,
            "quality_reference": str(args.correctness_report),
            "oom": False,
            "resumed": False,
        }
        try:
            lr = long_seq_chunked(
                lambda t0, d: _build_scene(
                    cfg,
                    width=width,
                    height=height,
                    mode=mode,
                    start=t0,
                    duration=d,
                    scale_scope="checkpoint_full",
                ),
                width=width,
                height=height,
                start=start,
                duration=duration,
                chunk=min(float(args.chunk), duration),
                cfg_ad=adaptive,
                backend=backend,
                near=near,
                eps=eps,
                Cp=cp,
                Cn=cn,
                event_artifact_path=(
                    case_dir / "pred_events.npz" if args.save_events else None
                ),
                progress_path=case_dir / "progress.json",
                resume_progress=bool(args.resume and profile == "full"),
                progress_signature={
                    "source_commit": source_commit,
                    "label": label,
                    "backend": backend,
                    "scale_scope": "checkpoint_full",
                    "resolution": "native",
                    "width": width,
                    "height": height,
                    "start": start,
                    "duration": duration,
                    "chunk": min(float(args.chunk), duration),
                },
                mean_q_max=mean_q_max,
                p95_q_max=p95_q_max,
            )
            scope_complete = bool(
                int(lr.get("actor_gaussians", 0)) > 0
                and int(lr.get("total_gaussians", 0))
                == int(lr.get("background_gaussians", 0))
                + int(lr.get("actor_gaussians", 0))
                and (
                    mode == "actor_only"
                    or int(lr.get("background_gaussians", 0)) > 0
                )
            )
            row = {
                **base,
                **lr,
                "scope_complete": scope_complete,
                "pass": bool(lr.get("pass_long") is True and scope_complete),
            }
        except Exception as exc:  # noqa: BLE001 - preserve a formal failure artifact
            error = repr(exc)
            row = {
                **base,
                "oom": "out of memory" in error.lower() or "oom" in error.lower(),
                "error": error,
                "pass": False,
            }
        finally:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        result_path.write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
        (args.out / "cases.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(
            json.dumps(
                {
                    key: row.get(key)
                    for key in (
                        "label",
                        "total_gaussians",
                        "event_count",
                        "total_Q",
                        "p95_total_Q",
                        "vram_peak_mb",
                        "wall_s",
                        "oom",
                        "pass",
                        "error",
                    )
                },
                default=str,
            ),
            flush=True,
        )
        return row

    if profile == "preflight":
        for mode in FORMAL_SCALE_MODES:
            run_case(mode, float(args.smoke_duration), "preflight")
    else:
        for duration in FORMAL_SCALE_DURATIONS:
            for mode in FORMAL_SCALE_MODES:
                run_case(mode, duration, "full_scale")

    decision = _production_scale_decision(
        rows,
        runtime_gate=runtime_gate,
        correctness_gate=correctness_gate,
        native_width=width,
        native_height=height,
    )
    preflight_pass = bool(
        profile == "preflight"
        and len(rows) == len(FORMAL_SCALE_MODES)
        and all(row.get("pass") is True for row in rows)
        and all(row.get("scale_scope") == "checkpoint_full" for row in rows)
        and all(row.get("resolution") == "native" for row in rows)
        and runtime_gate.get("valid") is True
        and correctness_gate.get("valid") is True
    )
    report = {
        "protocol_version": protocol_version,
        "profile": profile,
        "backend": args.backend,
        "backend_resolved": backend,
        "source_commit": source_commit,
        "scope_definition": (
            "checkpoint_full means every Background checkpoint Gaussian plus every "
            "Gaussian of the preregistered actor; actor_only excludes Background"
        ),
        "native_resolution": {"width": width, "height": height},
        "frozen_adaptive": {
            "error_ratio": adaptive["error_ratio"],
            "curve_ratio": adaptive["curve_ratio"],
            "min_dt": adaptive["min_dt"],
            "max_depth": adaptive["max_subdivision_depth"],
        },
        "concurrent_gpu_policy": (
            "Other GPU workloads are allowed and are never stopped by this runner; "
            "wall time and OOM reflect the observed shared-GPU environment."
        ),
        "runtime_gate": runtime_gate,
        "correctness_gate": correctness_gate,
        "cases": rows,
        "decision": decision,
        "preflight_pass": preflight_pass,
        "production_scale_pass": bool(
            profile == "full" and decision["production_scale_pass"]
        ),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    run_pass = report["preflight_pass"] if profile == "preflight" else report[
        "production_scale_pass"
    ]
    print(
        f"[scale] DONE profile={profile} pass={run_pass} "
        f"production_scale_pass={report['production_scale_pass']}",
        flush=True,
    )
    return 0 if run_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
