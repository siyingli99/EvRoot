"""Adapters for the open-source RGB-to-event baselines used in the paper."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch

from evroot.sensor.event_state import EventBatch, sort_events_stable


def render_gray_frames(
    scene,
    frames_dir: Path,
    *,
    start: float,
    end: float,
    fps: float,
    near: float,
    cache_signature: str,
) -> Dict[str, Any]:
    """Render the stock-gsplat RGB path once and cache grayscale PNG frames."""
    from PIL import Image
    from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend
    from experiments.scripts.evaluation_core import _to_cuda

    frames_dir.mkdir(parents=True, exist_ok=True)
    from evroot.evaluation.time_grid import regular_time_grid
    times=regular_time_grid(start,end,1./fps)
    expected = [frames_dir / f"{index:09d}.png" for index in range(times.size)]
    metadata_path = frames_dir.parent / "frames.json"
    prior = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    complete = (
        all(path.is_file() for path in expected)
        and prior.get("cache_signature") == cache_signature
        and float(prior.get("start", float("nan"))) == float(start)
        and float(prior.get("end", float("nan"))) == float(end)
        and float(prior.get("fps", float("nan"))) == float(fps)
    )
    started = time.perf_counter()
    if not complete:
        for path in frames_dir.glob("*.png"):
            path.unlink()
        renderer = GsplatPrimalBackend(near_plane=near, require_cuda=True)
        from evroot.renderer.scene_primal_session import ScenePrimalRenderSession
        session=ScenePrimalRenderSession(scene,renderer)
        for index, timestamp in enumerate(times.tolist()):
            rgb = session(float(timestamp)).rgb.detach().cpu().numpy()
            gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            Image.fromarray(np.clip(np.rint(gray * 255.0), 0, 255).astype(np.uint8)).save(expected[index])
        generation_render_wall_s = time.perf_counter() - started
    else:
        generation_render_wall_s = float(
            prior.get("generation_render_wall_s", prior.get("render_wall_s", float("nan")))
        )
    timestamps = frames_dir.parent / "timestamps.txt"
    timestamps.write_text("\n".join(f"{value:.12f}" for value in times) + "\n")
    metadata = {
        "start": float(start),
        "end": float(end),
        "fps": float(fps),
        "count": int(times.size),
        # Preserve the original generation cost on cache hits so every RGB
        # baseline can report the same full-pipeline cost independent of order.
        "generation_render_wall_s": generation_render_wall_s,
        "cache_call_wall_s": time.perf_counter() - started,
        "cached": bool(complete),
        "cache_signature": cache_signature,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def run_v2e_baseline(
    frames_dir: Path,
    output_dir: Path,
    *,
    fps: float,
    width: int,
    height: int,
    start: float,
    end: float,
    cp: float,
    cn: float,
    root: Path,
    sensor_settings: Dict[str, float] | None = None,
) -> Tuple[EventBatch, Dict[str, Any]]:
    from evroot.baselines.convert_v2e_events import convert_v2e_events
    from evroot.baselines.run_v2e import build_v2e_command, run_v2e
    from evroot.io.event_reader import EventReader

    output_dir.mkdir(parents=True, exist_ok=True)
    settings = sensor_settings or {}
    command = build_v2e_command(
        frames_dir,
        output_dir / "raw",
        input_fps=fps,
        width=width,
        height=height,
        pos_threshold=cp,
        neg_threshold=cn,
        sigma_threshold=float(settings.get("sigma_threshold", 0.0)),
        cutoff_hz=float(settings.get("cutoff_hz", 0.0)),
        leak_rate_hz=float(settings.get("leak_rate_hz", 0.0)),
        shot_noise_rate_hz=float(settings.get("shot_noise_rate_hz", 0.0)),
        refractory_period=float(settings.get("refractory_period", 0.0)),
        seed=42,
        repo_root=root,
    )
    started = time.perf_counter()
    run_v2e(command, output_dir / "command.txt")
    runtime = time.perf_counter() - started
    converted = output_dir / "events.h5"
    n = convert_v2e_events(
        output_dir / "raw" / "events_v2e_raw.h5",
        converted,
        width=width,
        height=height,
        start_time=start,
        end_time=end,
        contrast_positive=cp,
        contrast_negative=cn,
        checkpoint="shared_rgb_input",
        scene_name=output_dir.name,
        v2e_params={"input_fps": fps, "ideal_no_noise": True, "seed": 42},
    )
    events, _ = EventReader(converted).read()
    return events, {"event_conversion_wall_s": runtime, "converted_events": int(n),
                    "sensor_settings": settings or {"mode": "ideal_no_noise"}}


def _resolve_executable(root: Path, configured: str) -> Path:
    path = Path(configured)
    return path if path.is_absolute() else root / path


def run_voltmeter_baseline(frames_dir, timestamps_file, output_dir, *, start, cp, cn, root):
    if cp != cn:
        raise ValueError('Voltmeter scalar gain calibration requires symmetric nominal contrast')
    repository=root/'third_party/DVS-Voltmeter'
    if not (repository/'src/simulator.py').is_file():
        raise FileNotFoundError('Official DVS-Voltmeter source missing')
    output_dir.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,str(root/'evroot/baselines/voltmeter_bridge.py'),
        '--repository',str(repository),'--frames',str(frames_dir),
        '--timestamps',str(timestamps_file),'--output',str(output_dir/'raw'),
        '--gain-scale',str(.2/cp),'--seed','42']
    before=time.perf_counter()
    with (output_dir/'stdout.log').open('w') as log:
        subprocess.check_call(command,stdout=log,stderr=subprocess.STDOUT,cwd=repository)
    elapsed=time.perf_counter()-before
    completion=json.loads((output_dir/'raw/completion.json').read_text())
    with np.load(output_dir/'raw/events.npz') as a:
        ev=EventBatch(torch.from_numpy(a['x'].astype(np.int32)),torch.from_numpy(a['y'].astype(np.int32)),
            torch.from_numpy(a['t'].astype(np.float64)*1e-6+start),
            torch.from_numpy(np.where(a['p']>0,1,-1).astype(np.int8)))
    return sort_events_stable(ev),dict(event_conversion_wall_s=elapsed,input_completion=completion,
        implementation='official EventSim',parameterization='DVS346 defaults; k1 scaled by .2/C on calibration only')


def run_v2ce_baseline(
    frames_dir: Path,
    output_dir: Path,
    *,
    fps: float,
    start: float,
    width: int,
    height: int,
    root: Path,
    settings: Dict[str, Any],
) -> Tuple[EventBatch, Dict[str, Any]]:
    repository = _resolve_executable(root, settings["repository"])
    python = _resolve_executable(root, settings["python"])
    weight = _resolve_executable(root, settings["weight"])
    missing = [str(path) for path in (repository / "v2ce.py", python, weight) if not path.exists()]
    if missing:
        raise FileNotFoundError("V2CE is not installed; missing: " + ", ".join(missing))
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "benchmark"
    entry = root / "experiments" / "scripts" / "run_v2ce_entry.py"
    command = [
        str(python), str(entry), "--repository", str(repository), "--seed", "42",
        "-f", str(frames_dir),
        "-o", str(output_dir), "--fps", str(int(round(fps))),
        "--max_frame_num", str(len(list(frames_dir.glob("*.png")))),
        "--infer_type", "center", "--width", str(width), "--height", str(height),
        "--model_path", str(weight), "--out_name_suffix", suffix,
        "--write_event_frame_video", "false", "--batch_size", "4", "--stage2_batch_size", "24",
    ]
    (output_dir / "command.txt").write_text(" ".join(command) + "\n")
    started = time.perf_counter()
    with (output_dir / "stdout.log").open("w") as log:
        subprocess.check_call(command, cwd=repository, stdout=log, stderr=subprocess.STDOUT)
    runtime = time.perf_counter() - started
    outputs = sorted(output_dir.glob(f"*-{suffix}-events.npz"))
    if len(outputs) != 1:
        raise RuntimeError(f"expected one V2CE event file, found {outputs}")
    with np.load(outputs[0]) as payload:
        array = payload["event_stream"]
    events = EventBatch(
        x=torch.from_numpy(np.asarray(array["x"], dtype=np.int32)),
        y=torch.from_numpy(np.asarray(array["y"], dtype=np.int32)),
        t=torch.from_numpy(np.asarray(array["timestamp"], dtype=np.float64) * 1e-6 + float(start)),
        p=torch.from_numpy(np.where(np.asarray(array["polarity"]) > 0, 1, -1).astype(np.int8)),
    )
    return sort_events_stable(events), {"event_conversion_wall_s": runtime, "source": str(outputs[0]),
        'native_timestamp_dtype':str(array.dtype['timestamp']),
        'native_timestamp_resolution_s':1e-6 if np.issubdtype(array.dtype['timestamp'],np.integer) else None,
        'native_timestamp_origin_s':float(start),
        'compatibility_patch':'Skip eager tensor reductions in debug logging; official model and event sampler unchanged'}


def run_esim_baseline(
    frames_dir: Path,
    timestamps_file: Path,
    output_dir: Path,
    *,
    start: float,
    cp: float,
    cn: float,
    root: Path,
    settings: Dict[str, Any],
) -> Tuple[EventBatch, Dict[str, Any]]:
    repository = _resolve_executable(root, settings["repository"])
    python = _resolve_executable(root, settings["python"])
    script = repository / "esim_torch" / "scripts" / "generate_events.py"
    missing = [str(path) for path in (python, script) if not path.exists()]
    if missing:
        raise FileNotFoundError("ESIM is not installed; missing: " + ", ".join(missing))
    # Official script discovers sequences with exactly imgs/ and timestamps.txt.
    input_sequence = output_dir / "input" / "sequence"
    input_sequence.mkdir(parents=True, exist_ok=True)
    image_link = input_sequence / "imgs"
    image_link.mkdir(parents=True, exist_ok=True)
    for old in image_link.glob("*.png"):
        old.unlink()
    for source in sorted(frames_dir.glob("*.png")):
        target = image_link / source.name
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    values = np.loadtxt(timestamps_file, dtype=np.float64) - float(start)
    (input_sequence / "timestamps.txt").write_text("\n".join(f"{v:.12f}" for v in values) + "\n")
    raw_out = output_dir / "raw"
    command = [str(python), str(root/'evroot/baselines/esim_bridge.py'),
        '--frames', str(image_link), '--timestamps', str(input_sequence/'timestamps.txt'),
        '--output', str(raw_out), '--cn', str(cn), '--cp', str(cp),
        '--epsilon', str(settings.get('log_epsilon', 1e-5))]
    (output_dir / "command.txt").write_text(" ".join(command) + "\n")
    started = time.perf_counter()
    with (output_dir / "stdout.log").open("w") as log:
        subprocess.check_call(command, cwd=repository, stdout=log, stderr=subprocess.STDOUT)
    runtime = time.perf_counter() - started
    completion = json.loads((raw_out/'completion.json').read_text())
    if completion.get('status') != 'complete' or completion['frames_read'] != len(values):
        raise RuntimeError('ESIM input processing was not verified')
    parts: List[EventBatch] = []
    for path in [raw_out/'events.npz']:
        with np.load(path) as payload:
            keys = set(payload.files)
            if not {"x", "y", "t", "p"}.issubset(keys):
                raise RuntimeError(f"unexpected ESIM fields in {path}: {sorted(keys)}")
            parts.append(
                EventBatch(
                    x=torch.from_numpy(payload["x"].astype(np.int32)),
                    y=torch.from_numpy(payload["y"].astype(np.int32)),
                    t=torch.from_numpy(payload["t"].astype(np.float64) * 1e-9 + float(start)),
                    p=torch.from_numpy(np.where(payload["p"] > 0, 1, -1).astype(np.int8)),
                )
            )
    if not parts:
        raise RuntimeError("ESIM produced no event chunks")
    return sort_events_stable(EventBatch.concat(parts)), {
        "event_conversion_wall_s": runtime,
        "chunks": len(parts),
        'input_completion': completion,
    }
