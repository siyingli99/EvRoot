from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from evroot.evaluation.basic_metrics import basic_metrics
from evroot.evaluation.event_voxel import event_count_map, event_voxel_grid
from evroot.evaluation.visualize_events import render_event_video, visualize_count_map
from evroot.io.event_reader import read_events


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel()
    b = b.ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _norm_l1(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.abs(a).sum() + np.abs(b).sum() + 1e-12
    return float(np.abs(a - b).sum() / denom)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel()
    b = b.ravel()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compare_streams(
    direct_h5: str | Path,
    v2e_h5: str | Path,
    output_dir: str | Path,
) -> Dict[str, Any]:
    """Agreement/difference diagnostics (not accuracy vs ground truth)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    d_batch, d_attrs = read_events(direct_h5)
    v_batch, v_attrs = read_events(v2e_h5)
    w, h = int(d_attrs["width"]), int(d_attrs["height"])
    t0, t1 = float(d_attrs["start_time"]), float(d_attrs["end_time"])
    dur = t1 - t0
    d_met = basic_metrics(d_batch, dur, w, h)
    v_met = basic_metrics(v_batch, dur, w, h)
    dc = event_count_map(d_batch, w, h)
    vc = event_count_map(v_batch, w, h)
    dv = event_voxel_grid(d_batch, w, h, t0, t1, bins=10)
    vv = event_voxel_grid(v_batch, w, h, t0, t1, bins=10)
    report = {
        "note": "agreement/difference diagnostics — v2e is not ground truth",
        "direct": d_met,
        "v2e": v_met,
        "event_count_ratio_direct_over_v2e": d_met["event_count"] / max(v_met["event_count"], 1),
        "positive_ratio_diff": d_met["positive_ratio"] - v_met["positive_ratio"],
        "count_map_pearson": _pearson(dc, vc),
        "count_map_normalized_l1": _norm_l1(dc, vc),
        "voxel_cosine_similarity": _cosine(dv, vv),
        "voxel_normalized_l1": _norm_l1(dv, vv),
    }
    visualize_count_map(direct_h5, output_dir / "direct_count_map.png")
    visualize_count_map(v2e_h5, output_dir / "v2e_count_map.png")
    try:
        render_event_video(direct_h5, output_dir / "direct_events.mp4")
        render_event_video(v2e_h5, output_dir / "v2e_events.mp4")
    except Exception as e:
        report["video_error"] = str(e)
    (output_dir / "comparison.json").write_text(json.dumps(report, indent=2))
    (output_dir / "report.md").write_text(
        "# Event stream agreement diagnostics\n\n"
        "v2e is **not** treated as ground truth.\n\n"
        f"```json\n{json.dumps(report, indent=2)}\n```\n"
    )
    return report
