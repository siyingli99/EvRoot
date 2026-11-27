"""Production direct 3DGS-to-event inference with bounded chunk state."""
from __future__ import annotations

from dataclasses import asdict
from evroot.evaluation.provenance import file_sha256
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np
import torch

from evroot.io.event_validator import validate_events
from evroot.io.event_writer import EventWriter
from evroot.io.metadata import EventStreamMetadata, config_hash, try_git_commit
from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
from evroot.time_models.event_time import EventTimeConfig, simulate_event_time


def _jsonable_diagnostics(diag) -> dict[str, Any]:
    result = {}
    for key, value in vars(diag).items():
        if isinstance(value, torch.Tensor):
            continue
        result[key] = value
    result["total_Q"] = diag.total_Q
    result["p95_total_Q"] = diag.p95_total_Q
    return result


def _core_code_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    from evroot.evaluation.provenance import content_fingerprint
    return content_fingerprint(root)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def _load_chunk_events(path: Path):
    from evroot.sensor.event_state import EventBatch

    with np.load(path, allow_pickle=False) as values:
        return EventBatch(
            x=torch.from_numpy(values["x"].copy()),
            y=torch.from_numpy(values["y"].copy()),
            t=torch.from_numpy(values["t"].copy()),
            p=torch.from_numpy(values["p"].copy()),
        )


def _load_chunk_state(path: Path):
    from evroot.sensor.event_state import EventState

    with np.load(path, allow_pickle=False) as values:
        return EventState(
            reference_signal=torch.from_numpy(values["reference_signal"].copy()),
            last_event_time=torch.from_numpy(values["last_event_time"].copy()),
            initialized=True,
        )


def run_event_time_inference(
    scene,
    output_dir: str | Path,
    *,
    start_time: float,
    end_time: float,
    width: int,
    height: int,
    event_time: EventTimeConfig | Mapping[str, Any],
    chunk_duration: float = 0.1,
    near_plane: float = 0.1,
    luminance_epsilon: float = 1e-6,
    checkpoint: str = "",
    scene_name: str = "scene",
    compression: str = "gzip",
    renderer_backend: str = "analytic_fused_cuda",
    compile_projection: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Run bounded-memory inference and write a validated HDF5 event stream.

    Each chunk carries the exact per-pixel contrast reference and last event
    timestamp into the next chunk. Renderer caches are bounded separately.
    """
    cfg = event_time if isinstance(event_time, EventTimeConfig) else EventTimeConfig.from_mapping(dict(event_time))
    cfg.validate()
    from evroot.renderer.backend_registry import resolve_backend

    if resolve_backend(renderer_backend) != "analytic_fused_cuda":
        raise ValueError("event-time inference currently requires analytic_fused_cuda")
    if not (math.isfinite(start_time + end_time + chunk_duration) and end_time > start_time and chunk_duration > 0):
        raise ValueError("invalid inference interval or chunk duration")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config_payload = {
        "event_time": asdict(cfg),
        "chunk_duration": chunk_duration,
        "near_plane": near_plane,
        "luminance_epsilon": luminance_epsilon,
        "renderer_backend": renderer_backend,
        "compile_projection": compile_projection,
        "renderer_signal": {name:__import__('os').environ.get(name,default) for name,default in (
            ('EVENTGS_RENDER_PRECISION','stock'),('EVENTGS_SUPPORT_POLICY','stock'),
            ('EVENTGS_ALPHA_EPS','1e-5'),('EVENTGS_PROJECTION_IMPL','matmul'),
            ('EVENTGS_TRANSMITTANCE_POLICY','stock'),('EVENTGS_TRANSMITTANCE_EPS','1e-5'),
            ('EVENTGS_SWEPT_CANDIDATES','0'),('EVENTGS_SCENE_DEVICE','cpu'),
            ('EVENTGS_SPARSE_TILE_INDEX','0'),('EVENTGS_RESIDENT_ACTORS','0'),
            ('EVENTGS_FUSED_PROJECT','0'),('EVENTGS_CPU_POSE_BACKEND','torch'),
            ('EVENTGS_QUERY_CACHE','legacy'),('EVENTGS_INDEX_OFFSETS','bincount'),
            ('EVENTGS_CONTROLLER_INDEX','legacy'),('EVENTGS_ACTIVE_DEPTH_SORT','0'),
            ('EVENTGS_ASYNC_TRANSFERS','0'),('EVENTGS_GPU_INTERVAL_CONTROL','0'),
            ('EVENTGS_DEFER_PRUNED_POTENTIAL','0'),
            ('EVENTGS_RIGID_CANDIDATES','0'),('EVENTGS_FILTER_LARGE_CANDIDATES','0'))},
    }
    run_payload = {
        "schema": "street_event_gs_inference_v2",
        "core_code_hash": _core_code_hash(),
        "config": config_payload,
        "start_time": start_time,
        "end_time": end_time,
        "width": width,
        "height": height,
        "checkpoint": checkpoint,
        "checkpoint_sha256": file_sha256(checkpoint) if checkpoint and Path(checkpoint).is_file() else None,
        "scene_name": scene_name,
    }
    run_hash = config_hash(run_payload)
    metadata = EventStreamMetadata(
        width=width,
        height=height,
        start_time=start_time,
        end_time=end_time,
        method="street_event_gs_event_time",
        scene_name=scene_name,
        checkpoint=checkpoint,
        contrast_positive=cfg.contrast_positive,
        contrast_negative=cfg.contrast_negative,
        config_hash=run_hash,
        git_commit=try_git_commit(Path(__file__).resolve().parents[1]),
        extras={"protocol": "event_time_v2"},
    )
    protocol_path = output / "run_protocol.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text())
        if existing.get("run_hash") != run_hash:
            raise RuntimeError(
                "output directory belongs to a different inference protocol; "
                "choose another --output directory"
            )
        if not resume:
            raise FileExistsError(
                f"inference output already exists: {output}; enable resume or choose another directory"
            )
    else:
        _atomic_json(protocol_path, {"run_hash": run_hash, **run_payload})
    chunk_root = output / "chunks"
    chunk_root.mkdir(exist_ok=True)
    session = SceneTangentRenderSession(
        scene,
        backend=renderer_backend,
        near_plane=near_plane,
        luminance_epsilon=luminance_epsilon,
        raster_mode="tiled",
        tile_size=cfg.tile_size,
        probe_horizon=cfg.base_dt,
        compile_projection=compile_projection,
        time_range=(start_time,end_time),
    )
    state = None
    chunks = []
    total_events = 0
    resumed_chunks = 0
    computed_chunks = 0
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    index = 0
    while True:
        chunk_start = start_time + index * chunk_duration
        if chunk_start >= end_time - 1e-12:
            break
        chunk_end = min(end_time, start_time + (index + 1) * chunk_duration)
        event_path = chunk_root / f"events_{index:05d}.npz"
        state_path = chunk_root / f"state_{index:05d}.npz"
        row_path = chunk_root / f"chunk_{index:05d}.json"
        if row_path.exists():
            if not (event_path.is_file() and state_path.is_file()):
                raise RuntimeError(f"completed chunk marker {row_path} has missing data")
            row = json.loads(row_path.read_text())
            expected = (index, chunk_start, chunk_end)
            actual = (row.get("index"), row.get("start"), row.get("end"))
            if actual != expected:
                raise RuntimeError(f"chunk protocol mismatch: expected {expected}, found {actual}")
            events = _load_chunk_events(event_path)
            errors = validate_events(events, width, height, chunk_start, chunk_end)
            if errors or len(events) != int(row.get("events", -1)):
                raise RuntimeError(f"invalid saved event chunk {index}: {errors}")
            state = _load_chunk_state(state_path)
            chunks.append(row)
            total_events += len(events)
            resumed_chunks += 1
            index += 1
            continue
        initial = session(chunk_start)
        before = time.perf_counter()
        events, state, diag = simulate_event_time(
            session,
            start_time=chunk_start,
            end_time=chunk_end,
            cfg=cfg,
            initial_state=state,
            initial_output=initial,
        )
        errors = validate_events(events, width, height, chunk_start, chunk_end)
        if errors:
            raise RuntimeError(f"invalid event chunk {index}: {errors}")
        _atomic_npz(
            event_path,
            x=events.x.detach().cpu().numpy().astype(np.int32),
            y=events.y.detach().cpu().numpy().astype(np.int32),
            t=events.t.detach().cpu().numpy().astype(np.float64),
            p=events.p.detach().cpu().numpy().astype(np.int8),
        )
        _atomic_npz(
            state_path,
            reference_signal=state.reference_signal.detach().cpu().numpy(),
            last_event_time=state.last_event_time.detach().cpu().numpy(),
        )
        row = {
            "index": index,
            "start": chunk_start,
            "end": chunk_end,
            "events": len(events),
            "wall_seconds": time.perf_counter() - before,
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
            "diagnostics": _jsonable_diagnostics(diag),
        }
        _atomic_json(row_path, row)
        chunks.append(row)
        total_events += len(events)
        computed_chunks += 1
        # Prepared projections before the terminal timestamp cannot be
        # referenced by a later chunk and are released explicitly.
        terminal_key = round(float(chunk_end), 12)
        terminal = session._prepared_cache.get(terminal_key)
        session._prepared_cache.clear()
        if terminal is not None:
            session._prepared_cache[terminal_key] = terminal
            session._prepared = terminal
            session._timestamp_key = terminal_key
        index += 1
    if state is None:
        raise RuntimeError("inference emitted no chunks")
    _atomic_npz(
        output / "terminal_state.npz",
        reference_signal=state.reference_signal.detach().cpu().numpy(),
        last_event_time=state.last_event_time.detach().cpu().numpy(),
    )
    assembly_started = time.perf_counter()
    with EventWriter(
        output / "events.h5",
        metadata,
        compression=compression,
        assume_sorted_chunks=True,
    ) as writer:
        for index in range(len(chunks)):
            writer.append(_load_chunk_events(chunk_root / f"events_{index:05d}.npz"))
    summary = {
        "status": "complete",
        "event_count": total_events,
        "runtime_seconds": time.perf_counter() - started,
        "assembly_seconds": time.perf_counter() - assembly_started,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "resumed_chunks": resumed_chunks,
        "computed_chunks": computed_chunks,
        "config": config_payload,
        "metadata": metadata.to_json(),
        "chunks": chunks,
    }
    _atomic_json(output / "diagnostics.json", summary)
    return summary
