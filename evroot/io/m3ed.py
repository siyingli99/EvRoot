"""M3ED event/calibration/pose I/O.

M3ED timestamps are integer microseconds. Public APIs in this module expose
seconds relative to a caller supplied sequence origin so they match EventBatch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import h5py
import numpy as np
import torch
import cv2

from evroot.sensor.event_state import EventBatch, sort_events_stable


@dataclass(frozen=True)
class M3EDCalibration:
    intrinsics: np.ndarray
    resolution: Tuple[int, int]
    distortion: np.ndarray
    distortion_model: str

    @property
    def K(self) -> np.ndarray:
        fx, fy, cx, cy = self.intrinsics.tolist()
        return np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _decode(value) -> str:
    item = np.asarray(value).reshape(-1)[0]
    return item.decode() if isinstance(item, (bytes, np.bytes_)) else str(item)


def read_event_calibration(data_h5: str | Path, camera: str = "prophesee/left") -> M3EDCalibration:
    base = f"/{camera.strip('/')}/calib"
    with h5py.File(data_h5, "r") as f:
        for name in ("intrinsics", "resolution", "distortion_coeffs", "distortion_model"):
            if f"{base}/{name}" not in f:
                raise KeyError(f"M3ED calibration dataset missing: {base}/{name}")
        intrinsics = np.asarray(f[f"{base}/intrinsics"], dtype=np.float64).reshape(4)
        resolution = tuple(int(v) for v in np.asarray(f[f"{base}/resolution"]).reshape(2))
        distortion = np.asarray(f[f"{base}/distortion_coeffs"], dtype=np.float64).reshape(-1)
        model = _decode(f[f"{base}/distortion_model"][...])
    return M3EDCalibration(intrinsics, resolution, distortion, model)


def sequence_time_bounds(data_h5: str | Path, camera: str = "prophesee/left") -> Tuple[int, int]:
    with h5py.File(data_h5, "r") as f:
        ts = f[f"/{camera.strip('/')}/t"]
        if len(ts) == 0:
            raise ValueError(f"empty M3ED event stream: {data_h5}")
        return int(ts[0]), int(ts[-1])


def _lower_bound(dataset, value: int) -> int:
    """Binary search an on-disk monotonic HDF5 vector without loading it."""
    lo, hi = 0, int(dataset.shape[0])
    while lo < hi:
        mid = (lo + hi) // 2
        if int(dataset[mid]) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def read_events(
    data_h5: str | Path,
    start_us: int,
    end_us: int,
    *,
    origin_us: int,
    camera: str = "prophesee/left",
    output_width: int | None = None,
    output_height: int | None = None,
    rectify: bool = True,
    roi: Tuple[int, int, int, int] | None = None,
) -> EventBatch:
    """Read a half-open M3ED time window and optionally resize its coordinates."""
    if end_us <= start_us:
        raise ValueError("end_us must be greater than start_us")
    base = f"/{camera.strip('/')}"
    with h5py.File(data_h5, "r") as f:
        tds = f[f"{base}/t"]
        lo = _lower_bound(tds, start_us)
        hi = _lower_bound(tds, end_us)
        x = np.asarray(f[f"{base}/x"][lo:hi], dtype=np.int64)
        y = np.asarray(f[f"{base}/y"][lo:hi], dtype=np.int64)
        t = np.asarray(tds[lo:hi], dtype=np.int64)
        p = np.asarray(f[f"{base}/p"][lo:hi])
    calib = read_event_calibration(data_h5, camera)
    source_width, source_height = calib.resolution
    if rectify and x.size:
        points = np.column_stack([x, y]).astype(np.float64).reshape(-1, 1, 2)
        if "equi" in calib.distortion_model.lower() or "fish" in calib.distortion_model.lower():
            rectified = cv2.fisheye.undistortPoints(points, calib.K.astype(np.float64), calib.distortion,
                                                    P=calib.K.astype(np.float64))
        else:
            rectified = cv2.undistortPoints(points, calib.K.astype(np.float64), calib.distortion,
                                            P=calib.K.astype(np.float64))
        x = np.rint(rectified[:, 0, 0]).astype(np.int64)
        y = np.rint(rectified[:, 0, 1]).astype(np.int64)
    if roi is not None and (output_width is not None or output_height is not None):
        raise ValueError("native ROI and coordinate resizing are mutually exclusive")
    width = int(output_width or source_width)
    height = int(output_height or source_height)
    if (width, height) != (source_width, source_height):
        x = np.floor((x.astype(np.float64) + 0.5) * width / source_width).astype(np.int64)
        y = np.floor((y.astype(np.float64) + 0.5) * height / source_height).astype(np.int64)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    if roi is not None:
        rx, ry, rw, rh = map(int, roi)
        if min(rx, ry) < 0 or rw <= 0 or rh <= 0 or rx+rw > source_width or ry+rh > source_height:
            raise ValueError("ROI outside native sensor")
        valid &= (x >= rx) & (x < rx+rw) & (y >= ry) & (y < ry+rh)
        x, y = x-rx, y-ry
    polarity = np.where(p.astype(bool), 1, -1).astype(np.int8)
    return sort_events_stable(
        EventBatch(
            x=torch.from_numpy(x[valid].astype(np.int32)),
            y=torch.from_numpy(y[valid].astype(np.int32)),
            t=torch.from_numpy((t[valid] - int(origin_us)).astype(np.float64) * 1e-6),
            p=torch.from_numpy(polarity[valid]),
        )
    )
