#!/usr/bin/env python3
"""Prepare M3ED camera motion, held-out windows, and COLMAP training input.

Events are read only to obtain stream bounds. They are never used to construct
or optimize the 3DGS scene. RGB/gray frames overlapping evaluation windows are
excluded from the reconstruction input.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import imageio.v3 as iio
import numpy as np
import torch
import cv2
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evroot.adapters.motion_bundle import MotionBundle, invert_se3_batch  # noqa: E402
from evroot.io.m3ed import read_event_calibration, sequence_time_bounds  # noqa: E402


ROLES = {
    "car_urban_day_penno_small_loop": "calibration",
    "car_urban_day_horse": "test_dynamic_stress",
    "car_urban_day_rittenhouse": "test_day",
}


def _timestamps(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim == 1:
        return values.astype(np.int64)
    return values.reshape(values.shape[0], -1)[:, 0].astype(np.int64)


def _interpolate_pose(ts: np.ndarray, c2w: np.ndarray, query: np.ndarray) -> np.ndarray:
    if query.min() < ts[0] or query.max() > ts[-1]:
        raise ValueError("image timestamps fall outside M3ED pose_gt coverage")
    translation = np.column_stack([np.interp(query, ts, c2w[:, i, 3]) for i in range(3)])
    rotations = Slerp(ts.astype(np.float64), Rotation.from_matrix(c2w[:, :3, :3]))(query.astype(np.float64))
    out = np.repeat(np.eye(4, dtype=np.float64)[None], len(query), axis=0)
    out[:, :3, :3] = rotations.as_matrix()
    out[:, :3, 3] = translation
    return out


def _qvec(R: np.ndarray) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    q = np.asarray([w, x, y, z])
    return -q if q[0] < 0 else q


def _calibration(f: h5py.File, camera: str):
    base = f"/{camera}/calib"
    values = np.asarray(f[f"{base}/intrinsics"], dtype=np.float64).reshape(4)
    resolution = tuple(int(v) for v in np.asarray(f[f"{base}/resolution"]).reshape(2))
    distortion = np.asarray(f[f"{base}/distortion_coeffs"], dtype=np.float64).reshape(-1)
    model_value = np.asarray(f[f"{base}/distortion_model"]).reshape(-1)[0]
    model = model_value.decode() if isinstance(model_value, (bytes, np.bytes_)) else str(model_value)
    transform = np.asarray(f[f"{base}/T_to_prophesee_left"], dtype=np.float64).reshape(4, 4)
    return values, resolution, distortion, model.lower(), transform


def _write_colmap_camera(path: Path, intrinsics, resolution, distortion, model) -> None:
    fx, fy, cx, cy = intrinsics
    width, height = resolution
    # Kalibr/OpenCV integer pixel centers -> COLMAP half-integer centers.
    params = [fx, fy, cx + .5, cy + .5]
    path.write_text(f"1 PINHOLE {width} {height} " + " ".join(f"{v:.12g}" for v in params) + "\n")


def _undistort(image: np.ndarray, intrinsics, distortion, model: str) -> np.ndarray:
    fx, fy, cx, cy = intrinsics
    K = np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    if "equi" in model or "fish" in model:
        return cv2.fisheye.undistortImage(image, K, np.asarray(distortion, dtype=np.float64), Knew=K)
    return cv2.undistort(image, K, np.asarray(distortion, dtype=np.float64), None, K)


def _read_binary_pcd_xyz(path: Path, max_points: int) -> np.ndarray:
    """Read a deterministic XYZ sample without loading the full PCD into RAM."""
    header = {}
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"invalid PCD header: {path}")
            text = line.decode("ascii").strip()
            if not text or text.startswith("#"):
                continue
            key, *values = text.split()
            header[key.upper()] = values
            if key.upper() == "DATA":
                break
        if header["DATA"][0].lower() != "binary":
            raise ValueError(f"M3ED global PCD must be uncompressed binary, got {header['DATA']} in {path}")
        fields = header["FIELDS"]
        sizes = [int(v) for v in header["SIZE"]]
        types = header["TYPE"]
        counts = [int(v) for v in header.get("COUNT", ["1"] * len(fields))]
        type_map = {("F", 4): "<f4", ("F", 8): "<f8", ("I", 1): "i1", ("I", 2): "<i2",
                    ("I", 4): "<i4", ("I", 8): "<i8", ("U", 1): "u1", ("U", 2): "<u2",
                    ("U", 4): "<u4", ("U", 8): "<u8"}
        dtype = np.dtype([(name, type_map[(kind, size)], count) if count > 1 else
                          (name, type_map[(kind, size)])
                          for name, size, kind, count in zip(fields, sizes, types, counts)])
        point_count = int(header.get("POINTS", [str(int(header["WIDTH"][0]) * int(header.get("HEIGHT", ["1"])[0]))])[0])
        data_offset = stream.tell()
    for field in ("x", "y", "z"):
        if field not in dtype.names:
            raise KeyError(f"PCD lacks {field}: {path}")
    expected_bytes = data_offset + point_count * dtype.itemsize
    if path.stat().st_size < expected_bytes:
        raise ValueError(
            f"truncated PCD payload: {path} ({path.stat().st_size} < {expected_bytes})"
        )
    if point_count == 0:
        return np.empty((0, 3), dtype=np.float64)

    print(f"scan PCD {path.name}: {point_count:,} points (memory mapped)", flush=True)
    records = np.memmap(path, dtype=dtype, mode="r", offset=data_offset, shape=(point_count,))
    chunk_points = 1_000_000

    # Count valid points first so the selected ranks exactly match the former
    # full-RAM implementation: filter non-finite XYZ, then sample uniformly.
    valid_count = 0
    for start in range(0, point_count, chunk_points):
        block = records[start:min(start + chunk_points, point_count)]
        finite = np.isfinite(block["x"]) & np.isfinite(block["y"]) & np.isfinite(block["z"])
        valid_count += int(np.count_nonzero(finite))
    if valid_count == 0:
        return np.empty((0, 3), dtype=np.float64)

    sample_count = min(valid_count, max_points)
    print(f"sample PCD: {valid_count:,} finite points -> {sample_count:,}", flush=True)
    target_ranks = np.linspace(0, valid_count - 1, sample_count, dtype=np.int64)
    xyz = np.empty((sample_count, 3), dtype=np.float64)
    seen_valid = 0
    written = 0
    for start in range(0, point_count, chunk_points):
        block = records[start:min(start + chunk_points, point_count)]
        finite = np.isfinite(block["x"]) & np.isfinite(block["y"]) & np.isfinite(block["z"])
        local_valid = np.flatnonzero(finite)
        next_seen = seen_valid + len(local_valid)
        end = int(np.searchsorted(target_ranks, next_seen, side="left"))
        if end > written:
            local_ranks = target_ranks[written:end] - seen_valid
            selected = local_valid[local_ranks]
            xyz[written:end, 0] = block["x"][selected]
            xyz[written:end, 1] = block["y"][selected]
            xyz[written:end, 2] = block["z"][selected]
            written = end
        seen_valid = next_seen
    if written != sample_count:
        raise RuntimeError(f"PCD sampling wrote {written} points, expected {sample_count}")
    return xyz


CALIBRATION_PROTOCOL = "opencv_to_colmap_half_v1"


def _check_calibration_cache(manifest_path: Path) -> None:
    if not manifest_path.exists():
        if (manifest_path.parent / "colmap").exists() or (manifest_path.parent / "trajectory").exists():
            raise RuntimeError(
                f"Uncertified M3ED pixel convention in {manifest_path.parent}; "
                "preserve these files and choose a new --out directory."
            )
        return
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("calibration_protocol") != CALIBRATION_PROTOCOL:
        raise RuntimeError(
            f"Legacy M3ED pixel convention in {manifest_path}; preserve the old "
            "reconstruction and prepare a new directory with --out. "
            "Reconstruct the shared 3DGS with the corrected calibration."
        )


def _resume_manifest(processed_root: Path, sequence: str, frame_stride: int,
                     holdout_margin_ms: float, max_points: int) -> dict | None:
    """Return compatible outputs; refuse implicit conversion of old cameras."""
    out = processed_root / sequence
    manifest_path = out / "manifest.json"
    _check_calibration_cache(manifest_path)
    required = [
        out / "trajectory/manifest.json",
        out / "colmap/sparse/0/cameras.txt",
        out / "colmap/sparse/0/images.txt",
        out / "colmap/sparse/0/points3D.txt",
    ]
    if not manifest_path.is_file() or not all(path.is_file() for path in required):
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
        reconstruction = manifest["reconstruction"]
        prior_margin = float(reconstruction.get("holdout_margin_ms", 100.0))
        prior_max_points = int(reconstruction.get("max_points", reconstruction["initial_lidar_points"]))
        image_count = sum(1 for _ in (out / "colmap/images").glob("*.png"))
        compatible = (
            manifest.get("sequence") == sequence
            and int(reconstruction["frame_stride"]) == frame_stride
            and prior_margin == holdout_margin_ms
            and prior_max_points == max_points
            and image_count == int(reconstruction["training_frames"])
            and int(reconstruction["initial_lidar_points"]) > 0
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return manifest if compatible else None


def prepare(sequence: str, raw_root: Path, processed_root: Path, frame_stride: int,
            holdout_margin_ms: float, max_points: int) -> dict:
    # Check before saving a trajectory or removing an existing COLMAP folder.
    _check_calibration_cache(processed_root / sequence / "manifest.json")
    print(f"prepare {sequence}...", flush=True)
    raw = raw_root / sequence
    data_path = raw / f"{sequence}_data.h5"
    pose_path = raw / f"{sequence}_pose_gt.h5"
    pcd_path = raw / f"{sequence}_global.pcd"
    if not data_path.is_file() or not pose_path.is_file() or not pcd_path.is_file():
        raise FileNotFoundError(f"missing M3ED files for {sequence}; run experiments/scripts/download_m3ed.py")
    event_start, event_end = sequence_time_bounds(data_path)
    with h5py.File(pose_path, "r") as f:
        pose_ts = np.asarray(f["/ts"], dtype=np.int64)
        world_to_event = np.asarray(f["/Cn_T_C0"], dtype=np.float64)
    valid = (pose_ts >= event_start) & (pose_ts <= event_end)
    pose_ts, world_to_event = pose_ts[valid], world_to_event[valid]
    strictly_increasing = np.r_[True, np.diff(pose_ts) > 0]
    pose_ts, world_to_event = pose_ts[strictly_increasing], world_to_event[strictly_increasing]
    if len(pose_ts) < 2:
        raise ValueError(f"insufficient pose_gt overlap for {sequence}")
    coverage_start, coverage_end = max(event_start, int(pose_ts[0])), min(event_end, int(pose_ts[-1]))
    duration_us = coverage_end - coverage_start
    window_us = 50_000
    if duration_us <= window_us:
        raise ValueError(f"less than 50 ms common event/pose coverage for {sequence}")
    windows = []
    for index, fraction in enumerate([0.2, 0.4, 0.6, 0.8]):
        center = coverage_start + int(duration_us * fraction)
        start = max(coverage_start, center - window_us // 2)
        end = min(coverage_end, start + window_us)
        windows.append({"id": f"w{index}", "start_us": start, "end_us": end,
                        "start_s": (start - event_start) * 1e-6, "end_s": (end - event_start) * 1e-6})
    event_c2w = np.linalg.inv(world_to_event)
    calib = read_event_calibration(data_path)
    bundle = MotionBundle(
        times=torch.from_numpy((pose_ts - event_start).astype(np.float64) * 1e-6),
        c2w=torch.from_numpy(event_c2w),
        w2c=invert_se3_batch(torch.from_numpy(event_c2w)),
        intrinsics=torch.from_numpy(calib.K), source_width=calib.resolution[0], source_height=calib.resolution[1],
        frame_dt=float(np.median(np.diff(pose_ts))) * 1e-6, camera_name="prophesee_left", source="M3ED pose_gt",
        source_path=str(pose_path), recentered=True, metadata={"sequence": sequence, "origin_us": event_start,
            "intrinsics_convention": "opencv"},
    )
    out = processed_root / sequence
    bundle.save(out / "trajectory")

    colmap = out / "colmap"
    images_dir, sparse = colmap / "images", colmap / "sparse/0"
    if colmap.exists():
        shutil.rmtree(colmap)
    images_dir.mkdir(parents=True)
    sparse.mkdir(parents=True)
    excluded = 0
    with h5py.File(data_path, "r") as f:
        camera = "ovc/left"
        frames = f[f"/{camera}/data"]
        frame_ts = _timestamps(f["/ovc/ts"][...])
        intrinsics, resolution, distortion, model, event_T_image = _calibration(f, camera)
        event_T_lidar = np.asarray(f["/ouster/calib/T_to_prophesee_left"], dtype=np.float64).reshape(4, 4)
        use = np.arange(0, min(len(frames), len(frame_ts)), max(1, frame_stride))
        margin = int(round(holdout_margin_ms * 1000.0))
        keep = []
        for i in use:
            t = int(frame_ts[i])
            if t < pose_ts[0] or t > pose_ts[-1]:
                continue
            if any(w["start_us"] - margin <= t < w["end_us"] + margin for w in windows):
                excluded += 1
                continue
            keep.append(i)
        if len(keep) < 20:
            raise ValueError(f"only {len(keep)} reconstruction frames remain for {sequence}")
        image_ts = frame_ts[np.asarray(keep)]
        event_pose = _interpolate_pose(pose_ts, event_c2w, image_ts)
        image_c2w = event_pose @ event_T_image
        image_lines = []
        for image_id, (source_index, c2w) in enumerate(zip(keep, image_c2w), start=1):
            image = np.asarray(frames[source_index])
            if image.ndim == 3 and image.shape[-1] == 1:
                image = image[..., 0]
            if image.ndim != 2:
                raise ValueError(f"unsupported M3ED grayscale frame shape: {image.shape}")
            image = _undistort(image, intrinsics, distortion, model)
            if image.ndim == 2:
                image = np.repeat(image[..., None], 3, axis=-1)
            elif image.ndim == 3 and image.shape[-1] == 1:
                image = np.repeat(image, 3, axis=-1)
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"undistorted M3ED frame is not RGB: {image.shape}")
            name = f"{image_id:06d}.png"
            iio.imwrite(images_dir / name, image)
            w2c = np.linalg.inv(c2w)
            q = _qvec(w2c[:3, :3])
            t = w2c[:3, 3]
            # The pinned pycolmap text reader stops at a blank observation
            # line.  A valid unmatched dummy observation keeps every camera.
            image_lines.append(
                f"{image_id} " + " ".join(f"{v:.12g}" for v in [*q, *t])
                + f" 1 {name}\n0 0 18446744073709551615\n"
            )
    _write_colmap_camera(sparse / "cameras.txt", intrinsics, resolution, distortion, model)
    (sparse / "images.txt").write_text("".join(image_lines))
    (sparse / "project.ini").write_text("image_path=../../images\n")
    points_l0 = _read_binary_pcd_xyz(pcd_path, max_points)
    points_c0 = (event_T_lidar[:3, :3] @ points_l0.T).T + event_T_lidar[:3, 3]
    with (sparse / "points3D.txt").open("w") as stream:
        for point_id, point in enumerate(points_c0, start=1):
            stream.write(f"{point_id} {point[0]:.8g} {point[1]:.8g} {point[2]:.8g} 128 128 128 1\n")
    manifest = {
        "schema_version": 1, "sequence": sequence, "role": ROLES.get(sequence, "extra"),
        "calibration_protocol": CALIBRATION_PROTOCOL,
        "origin_us": event_start, "event_end_us": event_end,
        "common_coverage_us": [coverage_start, coverage_end], "duration_s": duration_us * 1e-6,
        "event_resolution": list(calib.resolution), "windows": windows,
        "reconstruction": {"camera": "ovc/left", "frame_stride": frame_stride,
                           "holdout_margin_ms": holdout_margin_ms, "max_points": max_points,
                           "training_frames": len(image_lines), "excluded_holdout_frames": excluded,
                           "initial_lidar_points": len(points_c0), "events_used_for_reconstruction": False,
                           "coordinate_normalization": False, "colmap_dir": str(colmap)},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"prepared {sequence}: {len(image_lines)} training frames, {len(windows)} held-out windows")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", nargs="+", default=list(ROLES))
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw/m3ed")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/m3ed")
    parser.add_argument("--frame-stride", type=int, default=3, help="OVC frame stride; 3 is about 10 Hz")
    parser.add_argument("--holdout-margin-ms", type=float, default=100.0)
    parser.add_argument("--max-points", type=int, default=300000)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.frame_stride <= 0 or args.holdout_margin_ms < 0 or args.max_points <= 0:
        parser.error("frame-stride/max-points must be positive and holdout-margin-ms cannot be negative")
    manifests = []
    for sequence in args.sequences:
        manifest = (_resume_manifest(args.out, sequence, args.frame_stride,
                                     args.holdout_margin_ms, args.max_points)
                    if args.resume else None)
        if manifest is None:
            manifest = prepare(sequence, args.raw_root, args.out, args.frame_stride,
                               args.holdout_margin_ms, args.max_points)
        else:
            print(f"resume {sequence}: existing preparation is complete")
        manifests.append(manifest)
    (args.out / "benchmark_manifest.json").write_text(json.dumps({"sequences": manifests}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
