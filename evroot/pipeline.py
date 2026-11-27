from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch

from evroot.io.event_validator import validate_events
from evroot.io.event_writer import EventWriter
from evroot.io.metadata import EventStreamMetadata, config_hash, try_git_commit
from evroot.sensor.comparator import ComparatorConfig, EventComparator
from evroot.sensor.step_policy import (
    FixedStepPolicy,
    IdentitySensorFrontend,
    UnlimitedReadout,
)


def _cfg_get(cfg: Any, *keys: str, default: Any = None) -> Any:
    cur = cfg
    for k in keys:
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(k, default if k == keys[-1] else None)
        else:
            cur = getattr(cur, k, default if k == keys[-1] else None)
    return default if cur is None else cur


def _looks_like_cfg(obj: Any) -> bool:
    if isinstance(obj, dict) and ("event_camera" in obj or "direct" in obj):
        return True
    if hasattr(obj, "event_camera") or hasattr(obj, "direct"):
        return True
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(obj):
            return True
    except Exception:
        pass
    return False


def run_direct_simulation(
    scene,
    cfg_or_output_dir: Union[str, Path, Any],
    output_dir: Optional[Union[str, Path]] = None,
    *,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    contrast_positive: float = 0.2,
    contrast_negative: float = 0.2,
    query_dt: float = 1e-3,
    min_query_dt: float = 3.125e-5,
    max_events_per_pixel_per_step: int = 16,
    luminance_epsilon: float = 1e-6,
    checkpoint: str = "",
    scene_name: str = "scene",
    config_obj: Optional[Dict[str, Any]] = None,
    compression: str = "gzip",
    renderer_backend: str = "reference",
) -> Dict[str, Any]:
    """Run direct tangent event simulation; write events.h5 under output_dir.

    Supported call styles:
      run_direct_simulation(scene, cfg, out_dir)
      run_direct_simulation(scene, out_dir, start_time=..., end_time=..., width=..., height=..., ...)
    """
    cfg = None
    if output_dir is not None or _looks_like_cfg(cfg_or_output_dir):
        cfg = cfg_or_output_dir
        out = Path(output_dir) if output_dir is not None else Path(str(_cfg_get(cfg, "output", "root", default="outputs"))) / "direct"
        start_time = float(_cfg_get(cfg, "scene", "start_time", default=0.0) if start_time is None else start_time)
        duration = float(_cfg_get(cfg, "scene", "duration", default=0.05))
        end_time = float(start_time + duration if end_time is None else end_time)
        width = int(_cfg_get(cfg, "event_camera", "width", default=64) if width is None else width)
        height = int(_cfg_get(cfg, "event_camera", "height", default=48) if height is None else height)
        contrast_positive = float(_cfg_get(cfg, "event_camera", "contrast_positive", default=contrast_positive))
        contrast_negative = float(_cfg_get(cfg, "event_camera", "contrast_negative", default=contrast_negative))
        luminance_epsilon = float(_cfg_get(cfg, "event_camera", "luminance_epsilon", default=luminance_epsilon))
        query_dt = float(_cfg_get(cfg, "direct", "query_dt", default=query_dt))
        min_query_dt = float(_cfg_get(cfg, "direct", "min_query_dt", default=min_query_dt))
        max_events_per_pixel_per_step = int(
            _cfg_get(cfg, "direct", "max_events_per_pixel_per_step", default=max_events_per_pixel_per_step)
        )
        checkpoint = str(_cfg_get(cfg, "scene", "checkpoint", default=checkpoint) or checkpoint)
        scene_name = str(_cfg_get(cfg, "scene", "name", default=scene_name) or scene_name)
        renderer_backend = str(
            _cfg_get(cfg, "renderer_backend", "name", default=None)
            or _cfg_get(cfg, "direct", "backend", default=renderer_backend)
            or renderer_backend
        )
        from evroot.renderer.backend_registry import render_backend_key

        # Map canonical names and legacy aliases; forbid silent fallback.
        renderer_backend = render_backend_key(renderer_backend)
        comp = _cfg_get(cfg, "output", "hdf5_compression", default=compression)
        compression = "gzip" if comp is True else (comp if comp else None)
        try:
            from omegaconf import OmegaConf

            config_obj = OmegaConf.to_container(cfg, resolve=True) if config_obj is None else config_obj
        except Exception:
            config_obj = dict(cfg) if isinstance(cfg, dict) and config_obj is None else config_obj
    else:
        out = Path(cfg_or_output_dir)
        if start_time is None or end_time is None or width is None or height is None:
            raise TypeError(
                "run_direct_simulation(scene, out_dir, ...) requires start_time, end_time, width, height"
            )

    assert start_time is not None and end_time is not None and width is not None and height is not None
    output_dir_path = out
    output_dir_path.mkdir(parents=True, exist_ok=True)

    from evroot.renderer.backend_registry import make_run_metadata, render_backend_key

    renderer_backend = render_backend_key(renderer_backend)
    make_run_metadata(renderer_backend, version="0.6", fallback_used=False).write_json(
        output_dir_path / "backend_run_metadata.json"
    )
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession

    render_session = SceneTangentRenderSession(
        scene,
        backend=renderer_backend,
        near_plane=0.1,
        luminance_epsilon=luminance_epsilon,
        require_cuda=True,
    )
    frontend = IdentitySensorFrontend()
    readout = UnlimitedReadout()
    step_policy = FixedStepPolicy(query_dt=query_dt)
    comparator = EventComparator(
        ComparatorConfig(
            contrast_positive=contrast_positive,
            contrast_negative=contrast_negative,
            max_events_per_pixel_per_step=max_events_per_pixel_per_step,
            min_query_dt=min_query_dt,
            anchor_reconciliation=True,
            overflow_policy="recursive_split",
        )
    )

    meta = EventStreamMetadata(
        width=width,
        height=height,
        start_time=start_time,
        end_time=end_time,
        method="direct_tangent",
        scene_name=scene_name,
        checkpoint=checkpoint,
        contrast_positive=contrast_positive,
        contrast_negative=contrast_negative,
        config_hash=config_hash(config_obj or {}),
        git_commit=try_git_commit(Path(__file__).resolve().parents[1]),
    )

    diagnostics = {
        "anchor_correction_count": 0,
        "overflow_splits": 0,
        "steps": 0,
        "max_events_in_pixel": 0,
    }
    t0 = time.time()
    state = None
    peak_events_warn = False

    with EventWriter(output_dir_path / "events.h5", meta, compression=compression or "") as writer:
        t = start_time
        while t < end_time - 1e-15:
            dt = step_policy.next_dt(t, end_time)
            if dt <= 0:
                break
            out_r = render_session(t)
            L, Ld = frontend(out_r.log_luminance, out_r.dlog_luminance_dt)
            if state is None:
                state = comparator.initialize(L, t)
            events, state, diag = comparator.solve(L, Ld, state, t, dt)
            if diag.overflow:
                diagnostics["overflow_splits"] += 1
            diagnostics["anchor_correction_count"] += diag.anchor_correction_count
            diagnostics["max_events_in_pixel"] = max(
                diagnostics["max_events_in_pixel"], diag.max_events_in_pixel
            )
            events = readout.accept(events)
            writer.append(events)
            diagnostics["steps"] += 1
            t += dt

        total_events = writer._count
        if total_events > 0 and diagnostics["anchor_correction_count"] / total_events > 0.01:
            peak_events_warn = True
            print(
                "[warn] anchor corrections > 1% of events; consider reducing query_dt"
            )

    runtime = {
        "runtime_seconds": time.time() - t0,
        "peak_gpu_memory_mb": (
            torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        ),
    }
    (output_dir_path / "metadata.json").write_text(json.dumps(meta.to_json(), indent=2))
    (output_dir_path / "runtime.json").write_text(json.dumps(runtime, indent=2))
    (output_dir_path / "diagnostics.json").write_text(
        json.dumps({**diagnostics, "anchor_warn": peak_events_warn}, indent=2)
    )

    from evroot.io.event_reader import read_events

    batch, _ = read_events(output_dir_path / "events.h5")
    errs = validate_events(batch, width, height, start_time, end_time)
    if errs:
        raise RuntimeError(f"direct events invalid: {errs}")

    return {
        "event_count": len(batch),
        "output_dir": str(output_dir_path),
        **runtime,
        **diagnostics,
    }
