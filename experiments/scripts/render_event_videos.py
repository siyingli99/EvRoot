#!/usr/bin/env python3
"""Generate PandaSet095 front-camera EvRoot/v2e comparison videos.

The default interval is the complete local front-camera MotionBundle.  Both
paths use all Background and RigidNodes checkpoint Gaussians with the original
ego and actor trajectories.  The RGB baseline renders that same scene through
stock gsplat, then runs the repository-pinned v2e.

Exactly three MP4 files are produced under ``<out>/videos``:

* ``evroot.mp4``
* ``v2e_rgb_baseline.mp4``
* ``comparison.mp4``
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.scripts.run_scale import (  # noqa: E402
    _event_sanity,
    _git_head,
)
from experiments.scripts.event_time_scale import run_event_time_scale  # noqa: E402


VIDEO_NAMES = {
    "method": "evroot.mp4",
    "baseline": "v2e_rgb_baseline.mp4",
    "comparison": "comparison.mp4",
}


def _build_complete_supported_scene(
    cfg: Dict[str, Any],
    *,
    width: int,
    height: int,
    start: float,
    duration: float,
):
    """Build all checkpoint nodes supported by the production adapter.

    Background is represented compactly through ``include_all_background``;
    every RigidNodes Gaussian is listed explicitly so actor identity and the
    original per-instance trajectory remain stable for the whole sequence.
    DriveStudio's binary frame visibility is linearly interpolated in opacity
    to give the direct continuous-time method a defined derivative.  Both the
    method and RGB->v2e baseline use this exact same continuous scene.
    """
    from evroot.adapters.gaussian_subset import GaussianSubset
    from evroot.adapters.gaussian_uid import GaussianUID
    from evroot.adapters.pandaset_scene import PandasetSceneAdapter

    scene_cfg = cfg["scene"]
    scene = PandasetSceneAdapter.from_checkpoint(
        ROOT / scene_cfg["checkpoint"],
        width=width,
        height=height,
        device="cpu",
        frame_dt=float(scene_cfg.get("frame_dt", 0.1)),
        actors_enabled=True,
        start_time=start,
        duration=duration,
        motion_bundle_path=ROOT / scene_cfg["motion_bundle"],
        sh_degree=int(cfg.get("appearance", {}).get("sh_degree", 3)),
        appearance_mode=str(cfg.get("appearance", {}).get("mode", "dc_only")),
    )
    point_ids = scene.bank.rigid_point_ids
    if point_ids is None:
        raise ValueError("PandaSet095 checkpoint has no RigidNodes point ids")
    ids = point_ids.view(-1).tolist()
    actor_uids = [
        GaussianUID("actor", str(int(instance_id)), local_index)
        for local_index, instance_id in enumerate(ids)
    ]
    background_count = int(scene.bank.bg_means.shape[0])
    nodes_ignored = list(scene.bank.meta.get("nodes_ignored", []))
    subset = GaussianSubset(
        uids=actor_uids,
        metadata={
            "role": "complete_supported_scene",
            "scale_scope": "complete_supported_scene",
            "include_all_background": True,
            "selected_actor_id": None,
            "background_count": background_count,
            "actor_count": len(actor_uids),
            "selected_count": background_count + len(actor_uids),
            "nodes_included": ["Background", "RigidNodes"],
            "nodes_ignored": nodes_ignored,
            "actor_visibility": "linear opacity between instances_fv knots",
            "selection_policy": (
                "all Background and all RigidNodes checkpoint Gaussians; "
                "no top-k or actor selection"
            ),
        },
    )
    scene.selected_actor_ids = None
    scene.interpolate_actor_visibility = True
    scene.extrapolate_invalid_actor_poses = True
    return scene.with_subset(subset)


def _json_dump(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_interval(
    motion_bundle_path: Path,
    start_time: Optional[float],
    duration: Optional[float],
) -> Tuple[float, float, Dict[str, Any]]:
    from evroot.adapters.motion_bundle import MotionBundle

    bundle = MotionBundle.load(motion_bundle_path)
    if bundle.camera_id != 0 or bundle.camera_name != "front":
        raise ValueError(
            "visualization requires PandaSet front_camera: expected camera_id=0 "
            f"and camera_name='front', got {bundle.camera_id}/{bundle.camera_name!r}"
        )
    bundle_start = float(bundle.times[0])
    bundle_end = float(bundle.times[-1])
    start = bundle_start if start_time is None else float(start_time)
    end = bundle_end if duration is None else start + float(duration)
    if start < bundle_start - 1e-12 or end > bundle_end + 1e-12 or end <= start:
        raise ValueError(
            f"requested [{start}, {end}] is outside front-camera bundle "
            f"[{bundle_start}, {bundle_end}]"
        )
    return start, end, bundle.to_dict_summary()


class _ScenePrimalRenderSession:
    """PNG encoding around the shared cached primal scene parameter session."""

    def __init__(self, scene, *, near_plane: float) -> None:
        from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend

        from evroot.renderer.scene_primal_session import ScenePrimalRenderSession
        self.session=ScenePrimalRenderSession(scene,GsplatPrimalBackend(near_plane=near_plane,require_cuda=True))

    @torch.inference_mode()
    def __call__(self, timestamp: float) -> np.ndarray:
        output=self.session(timestamp)
        return output.rgb.clamp(0,1).mul(255.0).round().to(torch.uint8).cpu().numpy()


def _render_rgb_sequence(
    scene,
    frames_dir: Path,
    *,
    start: float,
    end: float,
    fps: float,
    near_plane: float,
    signature: Dict[str, Any],
    resume: bool,
) -> Dict[str, Any]:
    from PIL import Image

    frames_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = frames_dir.parent / "frames.json"
    count = int(round((end - start) * fps)) + 1
    expected_names = [f"{index:09d}.png" for index in range(count)]
    if metadata_path.is_file():
        old = json.loads(metadata_path.read_text())
        if old.get("signature") != signature:
            raise RuntimeError(
                f"RGB frame signature mismatch at {metadata_path}; choose a new "
                "--out directory or remove the old visualization output"
            )
    existing_names = {path.name for path in frames_dir.glob("*.png")}
    unexpected = sorted(existing_names.difference(expected_names))
    if unexpected:
        raise RuntimeError(
            f"unexpected RGB frames under {frames_dir}: {unexpected[:5]}"
        )
    if not resume and existing_names:
        raise RuntimeError(
            f"RGB frames already exist under {frames_dir}; pass --resume or use "
            "a new --out directory"
        )

    session = _ScenePrimalRenderSession(scene, near_plane=near_plane)
    started = time.perf_counter()
    for index, name in enumerate(expected_names):
        path = frames_dir / name
        if resume and path.is_file():
            continue
        timestamp = min(start + index / fps, end)
        rgb = session(timestamp)
        Image.fromarray(rgb).save(path)
        if index == 0 or (index + 1) % 100 == 0 or index + 1 == count:
            print(
                f"[video] RGB frames {index + 1}/{count} t={timestamp:.4f}s",
                flush=True,
            )

    payload = {
        "signature": signature,
        "start_time": start,
        "end_time": end,
        "duration": end - start,
        "input_fps": fps,
        "num_frames": count,
        "elapsed_this_attempt_s": time.perf_counter() - started,
        "frames_dir": str(frames_dir),
    }
    _json_dump(metadata_path, payload)
    return payload


def _load_method_events(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path) as saved:
        return {
            "x": saved["x"].astype(np.int64, copy=True),
            "y": saved["y"].astype(np.int64, copy=True),
            "t": saved["t"].astype(np.float64, copy=True),
            "p": saved["p"].astype(np.int8, copy=True),
        }


def _load_h5_events(path: Path) -> Dict[str, np.ndarray]:
    from evroot.io.event_reader import read_events

    events, _ = read_events(path)
    return {
        "x": events.x.numpy().astype(np.int64, copy=False),
        "y": events.y.numpy().astype(np.int64, copy=False),
        "t": events.t.numpy().astype(np.float64, copy=False),
        "p": events.p.numpy().astype(np.int8, copy=False),
    }


def _validate_video_events(
    events: Dict[str, np.ndarray],
    *,
    width: int,
    height: int,
    start: float,
    end: float,
    label: str,
) -> None:
    sizes = {key: int(np.asarray(events[key]).size) for key in ("x", "y", "t", "p")}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"{label} event arrays have different sizes: {sizes}")
    if sizes["t"] == 0:
        return
    if not np.isfinite(events["t"]).all() or np.any(np.diff(events["t"]) < 0):
        raise ValueError(f"{label} timestamps are non-finite or non-monotonic")
    if (
        events["x"].min() < 0
        or events["x"].max() >= width
        or events["y"].min() < 0
        or events["y"].max() >= height
    ):
        raise ValueError(f"{label} event coordinates are outside the sensor")
    if events["t"].min() < start - 1e-9 or events["t"].max() > end + 1e-9:
        raise ValueError(f"{label} timestamps are outside [{start}, {end}]")
    if not np.isin(events["p"], (-1, 1)).all():
        raise ValueError(f"{label} has invalid polarity values")


def _event_planes(
    events: Dict[str, np.ndarray],
    left: int,
    right: int,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if right <= left:
        zeros = np.zeros((height, width), dtype=np.float32)
        return zeros, zeros.copy()
    x = events["x"][left:right]
    y = events["y"][left:right]
    polarity = events["p"][left:right]
    flat = y * width + x
    pos = np.bincount(flat[polarity > 0], minlength=width * height)
    neg = np.bincount(flat[polarity < 0], minlength=width * height)
    return (
        pos.reshape(height, width).astype(np.float32),
        neg.reshape(height, width).astype(np.float32),
    )


def _colorize_event_planes(
    pos: np.ndarray,
    neg: np.ndarray,
    *,
    normalization: float,
) -> np.ndarray:
    denom = math.log1p(max(float(normalization), 1.0))
    pos_strength = np.clip(np.log1p(pos) / denom, 0.0, 1.0)
    neg_strength = np.clip(np.log1p(neg) / denom, 0.0, 1.0)
    frame = np.zeros((*pos.shape, 3), dtype=np.float32)
    frame[..., 0] = np.maximum(frame[..., 0], pos_strength)
    frame[..., 1] = np.maximum(frame[..., 1], neg_strength * 0.55)
    frame[..., 2] = np.maximum(frame[..., 2], neg_strength)
    return np.rint(frame * 255.0).astype(np.uint8)


def _joint_normalization(planes: Iterable[np.ndarray]) -> float:
    nonzero = [plane[plane > 0] for plane in planes if np.any(plane > 0)]
    if not nonzero:
        return 1.0
    return max(1.0, float(np.percentile(np.concatenate(nonzero), 99.0)))


def _add_title(frame: np.ndarray, text: str, *, scale: int) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    enlarged = np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)
    bar_height = 42
    canvas = Image.new(
        "RGB", (enlarged.shape[1], enlarged.shape[0] + bar_height), (18, 18, 18)
    )
    canvas.paste(Image.fromarray(enlarged), (0, bar_height))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    draw.text((10, 9), text, fill=(240, 240, 240), font=font)
    return np.asarray(canvas)


def _render_videos(
    method_events: Dict[str, np.ndarray],
    baseline_events: Dict[str, np.ndarray],
    videos_dir: Path,
    *,
    width: int,
    height: int,
    start: float,
    end: float,
    fps: float,
    scale: int,
) -> Dict[str, Any]:
    import imageio.v2 as imageio

    videos_dir.mkdir(parents=True, exist_ok=True)
    paths = {key: videos_dir / name for key, name in VIDEO_NAMES.items()}
    frame_count = int(math.ceil((end - start) * fps))
    method_t = method_events["t"]
    baseline_t = baseline_events["t"]
    writer_kwargs = {
        "fps": fps,
        "codec": "libx264",
        "pixelformat": "yuv420p",
        "macro_block_size": 2,
        "ffmpeg_params": [
            "-crf",
            "18",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
        ],
    }
    with ExitStack() as stack:
        writers = {
            key: stack.enter_context(
                closing(imageio.get_writer(path, **writer_kwargs))
            )
            for key, path in paths.items()
        }
        for frame_index in range(frame_count):
            frame_start = start + frame_index / fps
            frame_end = min(start + (frame_index + 1) / fps, end)
            final_frame = frame_index + 1 == frame_count
            right_side = "right" if final_frame else "left"
            ml = int(np.searchsorted(method_t, frame_start, side="left"))
            mr = int(np.searchsorted(method_t, frame_end, side=right_side))
            bl = int(np.searchsorted(baseline_t, frame_start, side="left"))
            br = int(np.searchsorted(baseline_t, frame_end, side=right_side))
            method_pos, method_neg = _event_planes(
                method_events, ml, mr, width, height
            )
            base_pos, base_neg = _event_planes(
                baseline_events, bl, br, width, height
            )
            normalization = _joint_normalization(
                (method_pos, method_neg, base_pos, base_neg)
            )
            method_frame = _colorize_event_planes(
                method_pos, method_neg, normalization=normalization
            )
            baseline_frame = _colorize_event_planes(
                base_pos, base_neg, normalization=normalization
            )
            relative_time = frame_end - start
            method_titled = _add_title(
                method_frame,
                f"EvRoot   t={relative_time:5.2f}s   events={mr - ml}",
                scale=scale,
            )
            baseline_titled = _add_title(
                baseline_frame,
                f"RGB -> v2e       t={relative_time:5.2f}s   events={br - bl}",
                scale=scale,
            )
            writers["method"].append_data(method_titled)
            writers["baseline"].append_data(baseline_titled)
            writers["comparison"].append_data(
                np.concatenate((method_titled, baseline_titled), axis=1)
            )
            if frame_index == 0 or (frame_index + 1) % 30 == 0:
                print(
                    f"[video] encoded {frame_index + 1}/{frame_count} frames",
                    flush=True,
                )
    return {
        "fps": fps,
        "frame_count": frame_count,
        "playback_duration_s": frame_count / fps,
        "scale": scale,
        "polarity_colors": {"positive": "red", "negative": "blue"},
        "normalization": "joint per-frame log-count p99 across both methods",
        "files": {key: str(path) for key, path in paths.items()},
    }


def _parse_stages(value: str) -> Tuple[str, ...]:
    if value.strip().lower() == "all":
        return ("method", "baseline", "videos")
    stages = tuple(item.strip().lower() for item in value.split(",") if item.strip())
    allowed = {"method", "baseline", "videos"}
    unknown = sorted(set(stages).difference(allowed))
    if unknown or not stages:
        raise argparse.ArgumentTypeError(
            f"stages must be all or a comma list from {sorted(allowed)}, got {value!r}"
        )
    return stages


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PandaSet095 front-camera EvRoot vs RGB->v2e videos"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/method.yaml",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs/videos",
    )
    parser.add_argument("--start-time", type=float, default=None)
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Default: complete front-camera MotionBundle interval.",
    )
    parser.add_argument("--method-chunk", type=float, default=0.1)
    parser.add_argument("--v2e-input-fps", type=float, default=1000.0)
    parser.add_argument("--video-fps", type=float, default=30.0)
    parser.add_argument("--video-scale", type=int, default=2)
    parser.add_argument("--stages", type=_parse_stages, default=_parse_stages("all"))
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    if args.method_chunk <= 0 or args.v2e_input_fps <= 0 or args.video_fps <= 0:
        raise ValueError("chunk and FPS values must be positive")
    if args.video_scale < 1:
        raise ValueError("video scale must be >= 1")

    cfg = yaml.safe_load(args.config.read_text())
    motion_path = ROOT / cfg["scene"]["motion_bundle"]
    start, end, bundle_summary = _resolve_interval(
        motion_path, args.start_time, args.duration
    )
    duration = end - start
    width = int(cfg["event_camera"]["width"])
    height = int(cfg["event_camera"]["height"])
    near = float(cfg["scene"].get("near_plane", 0.1))
    cp = float(cfg["event_camera"]["contrast_positive"])
    cn = float(cfg["event_camera"]["contrast_negative"])
    eps = float(cfg["event_camera"]["luminance_epsilon"])
    backend = str(cfg["renderer_backend"]["name"])
    source_commit = _git_head()
    config_sha256 = _sha256(args.config)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    signature = {
        "scene": "pandaset095",
        "camera_id": 0,
        "camera_name": "front",
        "mode": "ego_actor",
        "scale_scope": "complete_supported_scene",
        "nodes_included": ["Background", "RigidNodes"],
        "actor_visibility": "linear opacity between instances_fv knots",
        "resolution": "native",
        "width": width,
        "height": height,
        "start_time": start,
        "end_time": end,
        "duration": duration,
        "contrast_positive": cp,
        "contrast_negative": cn,
        "appearance_mode": cfg.get("appearance", {}).get("mode"),
        "sh_degree": cfg.get("appearance", {}).get("sh_degree"),
        "backend": backend,
        "config_sha256": config_sha256,
        "source_commit": source_commit,
    }
    manifest = {
        "signature": signature,
        "motion_bundle": bundle_summary,
        "stages": list(args.stages),
        "other_gpu_process_policy": "never stop or modify other GPU processes",
    }
    _json_dump(out / "manifest.json", manifest)
    print(
        f"[video] PandaSet095 front_camera [{start:.3f}, {end:.3f}] "
        f"duration={duration:.3f}s {width}x{height}",
        flush=True,
    )

    method_dir = out / "method"
    method_events_path = method_dir / "events.npz"
    method_result_path = method_dir / "result.json"
    if "method" in args.stages:
        reuse_method = False
        if args.resume and method_events_path.is_file() and method_result_path.is_file():
            previous = json.loads(method_result_path.read_text())
            reuse_method = previous.get("visualization_signature") == signature
        if reuse_method:
            print(f"[video] reuse EvRoot events: {method_events_path}", flush=True)
        else:
            event_time = dict(cfg["event_time"])
            event_time["contrast_positive"] = cp
            event_time["contrast_negative"] = cn
            rules = cfg.get("pass_rules", {})
            scene = _build_complete_supported_scene(
                cfg,
                width=width,
                height=height,
                start=start,
                duration=duration,
            )
            method_result = run_event_time_scale(
                scene,
                method_dir,
                width=width,
                height=height,
                start=start,
                duration=duration,
                chunk=min(args.method_chunk, duration),
                config=event_time,
                backend=backend,
                near=near,
                eps=eps,
                checkpoint=cfg["scene"]["checkpoint"],
                scene_name="pandaset_095_video",
                resume=args.resume,
                mean_q_max=float(rules.get("mean_Q_max", 4.0)),
                p95_q_max=float(rules.get("p95_Q_max", 8.0)),
            )
            method_result["visualization_signature"] = signature
            _json_dump(method_result_path, method_result)
        _release_cuda()

    baseline_dir = out / "baseline_v2e"
    baseline_events_path = baseline_dir / "events.h5"
    baseline_result_path = baseline_dir / "result.json"
    baseline_signature = {
        **signature,
        "stage": "baseline_v2e",
        "input_fps": args.v2e_input_fps,
        "sigma_threshold": 0.0,
        "cutoff_hz": 0.0,
        "leak_rate_hz": 0.0,
        "shot_noise_rate_hz": 0.0,
        "refractory_period": 0.0,
        "seed": 42,
    }
    if "baseline" in args.stages:
        reuse_baseline = False
        if (
            args.resume
            and baseline_events_path.is_file()
            and baseline_result_path.is_file()
        ):
            previous = json.loads(baseline_result_path.read_text())
            reuse_baseline = previous.get("visualization_signature") == baseline_signature
        if reuse_baseline:
            print(f"[video] reuse v2e events: {baseline_events_path}", flush=True)
        else:
            from evroot.baselines.convert_v2e_events import convert_v2e_events
            from evroot.baselines.run_v2e import (
                build_v2e_command,
                run_v2e,
                v2e_available,
            )

            if not v2e_available(ROOT):
                raise FileNotFoundError(
                    f"v2e is missing at {ROOT / 'third_party/v2e/v2e.py'}; "
                    "run bash experiments/scripts/setup_v2e.sh"
                )
            scene = _build_complete_supported_scene(
                cfg,
                width=width,
                height=height,
                start=start,
                duration=duration,
            )
            frames_meta = _render_rgb_sequence(
                scene,
                baseline_dir / "frames",
                start=start,
                end=end,
                fps=args.v2e_input_fps,
                near_plane=near,
                signature=baseline_signature,
                resume=args.resume,
            )
            del scene
            _release_cuda()
            raw_dir = baseline_dir / "raw"
            command = build_v2e_command(
                baseline_dir / "frames",
                raw_dir,
                input_fps=args.v2e_input_fps,
                width=width,
                height=height,
                pos_threshold=cp,
                neg_threshold=cn,
                sigma_threshold=0.0,
                cutoff_hz=0.0,
                leak_rate_hz=0.0,
                shot_noise_rate_hz=0.0,
                refractory_period=0.0,
                seed=42,
                repo_root=ROOT,
            )
            run_v2e(command, baseline_dir / "v2e_command.txt")
            count = convert_v2e_events(
                raw_dir / "events_v2e_raw.h5",
                baseline_events_path,
                width=width,
                height=height,
                start_time=start,
                end_time=end,
                contrast_positive=cp,
                contrast_negative=cn,
                checkpoint=str(cfg["scene"]["checkpoint"]),
                scene_name="pandaset095_front_complete_supported_scene",
                v2e_params=baseline_signature,
            )
            from evroot.io.event_reader import read_events

            baseline_events, _ = read_events(baseline_events_path)
            result = {
                "visualization_signature": baseline_signature,
                "frames": frames_meta,
                "event_count": int(count),
                "sanity": _event_sanity(
                    baseline_events,
                    width=width,
                    height=height,
                    t_start=start,
                    t_end=end,
                ),
            }
            _json_dump(baseline_result_path, result)

    if "videos" in args.stages:
        if not method_events_path.is_file() or not baseline_events_path.is_file():
            raise FileNotFoundError(
                "video stage requires both event streams; run --stages all or "
                "generate method and baseline first"
            )
        method_events = _load_method_events(method_events_path)
        baseline_events = _load_h5_events(baseline_events_path)
        _validate_video_events(
            method_events,
            width=width,
            height=height,
            start=start,
            end=end,
            label="EvRoot",
        )
        _validate_video_events(
            baseline_events,
            width=width,
            height=height,
            start=start,
            end=end,
            label="v2e",
        )
        video_result = _render_videos(
            method_events,
            baseline_events,
            out / "videos",
            width=width,
            height=height,
            start=start,
            end=end,
            fps=args.video_fps,
            scale=args.video_scale,
        )
        video_result["method_event_count"] = int(method_events["t"].size)
        video_result["baseline_event_count"] = int(baseline_events["t"].size)
        video_result["signature"] = signature
        _json_dump(out / "videos" / "video_manifest.json", video_result)
        print(json.dumps(video_result["files"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
