"""Shared restartable long-sequence wrapper for the event-time method."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict

from experiments.scripts.run_scale import (
    GATE_EPS,
    _event_sanity,
    _save_event_batch,
    _scene_gaussian_counts,
)


def run_event_time_scale(
    scene,
    case_dir: Path,
    *,
    width: int,
    height: int,
    start: float,
    duration: float,
    chunk: float,
    config: Dict[str, Any],
    backend: str,
    near: float,
    eps: float,
    checkpoint: str,
    scene_name: str,
    resume: bool,
    mean_q_max: float,
    p95_q_max: float,
) -> Dict[str, Any]:
    from evroot.inference import run_event_time_inference
    from evroot.io.event_reader import read_events

    stream_dir = case_dir / "stream"
    summary = run_event_time_inference(
        scene,
        stream_dir,
        start_time=start,
        end_time=start + duration,
        width=width,
        height=height,
        event_time=config,
        chunk_duration=chunk,
        near_plane=near,
        luminance_epsilon=eps,
        checkpoint=checkpoint,
        scene_name=scene_name,
        renderer_backend=backend,
        compile_projection=__import__('os').environ.get('EVENTGS_COMPILE_PROJECTION', '0') == '1',
        resume=resume,
    )
    events, _ = read_events(stream_dir / "events.h5")
    sanity = _event_sanity(
        events,
        width=width,
        height=height,
        t_start=start,
        t_end=start + duration,
    )
    chunk_rows = summary["chunks"]
    base_weight = sum(float(row["diagnostics"]["base_weight"]) for row in chunk_rows)
    billed_cost = sum(
        float(row["diagnostics"]["total_Q"])
        * float(row["diagnostics"]["base_weight"])
        for row in chunk_rows
    )
    per_base = [
        float(value)
        for row in chunk_rows
        for value in row["diagnostics"].get('query_ffe_by_time_bin',row["diagnostics"]["base_interval_total_ffe"])
    ]
    ordered = sorted(per_base)
    p95_q = (
        ordered[min(len(ordered) - 1, math.ceil(.95 * len(ordered)) - 1)]
        if ordered
        else float("nan")
    )
    total_q = billed_cost / base_weight if base_weight else float("nan")
    unresolved = sum(
        int(row["diagnostics"].get("n_quality_unresolved_pixels", 0))
        + int(row["diagnostics"].get("n_unresolved_overflow", 0))
        for row in chunk_rows
    )
    floor_accepted = sum(int(row["diagnostics"].get("n_floor_accepted_pixels", 0)) for row in chunk_rows)
    floor_records = [rec for row in chunk_rows for rec in row["diagnostics"].get("floor_accepted", [])]
    peak_gpu_memory_bytes = max(
        [int(summary["peak_gpu_memory_bytes"])]
        + [int(row.get("peak_gpu_memory_bytes", 0)) for row in chunk_rows]
    )
    artifact = _save_event_batch(
        case_dir / "events.npz", events, start=start, end=start + duration
    )
    counts = _scene_gaussian_counts(scene)
    return {
        "duration": duration,
        "chunk": chunk,
        **counts,
        "wall_s": float(summary["runtime_seconds"]),
        "method_wall_s": sum(float(row["wall_seconds"]) for row in chunk_rows),
        "vram_peak_mb": float(peak_gpu_memory_bytes) / (1024 ** 2),
        "n_chunks": len(chunk_rows),
        "resumed_chunks": int(summary["resumed_chunks"]),
        "event_count": len(events),
        "event_rate_hz": len(events) / duration,
        "base_weight": base_weight,
        "total_Q": total_q,
        "p95_total_Q": p95_q,
        "q_note": "full-frame-equivalent rendered area; common initialization excluded",
        "scene_load_once": True,
        "event_artifact": artifact,
        "hdf5_event_artifact": str((stream_dir / "events.h5").resolve()),
        "chunks": chunk_rows,
        "merged_sanity": sanity,
        "unresolved": unresolved,
        "floor_accepted_pixels": floor_accepted,
        "floor_accepted_records": floor_records,
        "pass_long": bool(sanity.get("ok", False))
        and unresolved == 0
        and total_q <= mean_q_max + GATE_EPS
        and p95_q <= p95_q_max + GATE_EPS,
    }
