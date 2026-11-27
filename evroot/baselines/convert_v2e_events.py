from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import h5py
import numpy as np
import torch

from evroot.io.event_validator import polarity_01_to_signed, validate_events
from evroot.io.event_writer import EventWriter
from evroot.io.metadata import EventStreamMetadata, config_hash, try_git_commit
from evroot.sensor.event_state import EventBatch, sort_events_stable


def convert_v2e_events(
    raw_h5: str | Path,
    out_h5: str | Path,
    *,
    width: int,
    height: int,
    start_time: float,
    end_time: float,
    contrast_positive: float,
    contrast_negative: float,
    checkpoint: str = "",
    scene_name: str = "scene",
    v2e_params: Optional[Dict[str, Any]] = None,
    time_unit: Optional[str] = None,
) -> int:
    raw_h5 = Path(raw_h5)
    with h5py.File(raw_h5, "r") as f:
        # v2e layouts vary; try common keys
        if "events" in f:
            g = f["events"]
            if isinstance(g, h5py.Dataset):
                data = np.asarray(g)
                if getattr(data.dtype, "names", None):
                    x = data["x"]
                    y = data["y"]
                    t = data["t"] if "t" in data.dtype.names else data["ts"]
                    p = data["p"] if "p" in data.dtype.names else data["pol"]
                elif data.ndim == 2 and data.shape[1] >= 4:
                    # v2e Emulator: rows are [t, x, y, p]
                    t = data[:, 0]
                    x = data[:, 1]
                    y = data[:, 2]
                    p = data[:, 3]
                else:
                    raise ValueError(f"Unsupported v2e events dataset shape/dtype: {data.shape} {data.dtype}")
            elif hasattr(g, "dtype") and getattr(g.dtype, "names", None):
                data = np.array(g)
                x = data["x"] if "x" in data.dtype.names else data[:, 0]
                y = data["y"] if "y" in data.dtype.names else data[:, 1]
                t = data["t"] if "t" in data.dtype.names else data[:, 2]
                p = data["p"] if "p" in data.dtype.names else data[:, 3]
            else:
                x = np.array(g["x"])
                y = np.array(g["y"])
                t = np.array(g["t"] if "t" in g else g["ts"])
                p = np.array(g["p"] if "p" in g else g["pol"])
        else:
            # flat datasets
            x = np.array(f["x"])
            y = np.array(f["y"])
            t = np.array(f["t"] if "t" in f else f["timestamp"])
            p = np.array(f["p"] if "p" in f else f["polarity"])

    raw_dtype = t.dtype
    n_dropped = 0
    t = t.astype(np.float64)
    if t.size == 0:
        unit = "s"
    else:
        unit = time_unit
        if unit is None:
            # Integer v2e timestamps are microseconds from the first input frame,
            # not from the first event. Do not infer units from t.max()>1000.
            unit = "us" if np.issubdtype(raw_dtype, np.integer) else "s"
        if unit == "us":
            t = t * 1e-6
        elif unit != "s":
            raise ValueError(f"time_unit must be 'us' or 's', got {unit!r}")
        t = t + float(start_time)
        keep = (t >= float(start_time) - 1e-12) & (t <= float(end_time) + 1e-12)
        n_dropped = int((~keep).sum())
        if n_dropped:
            t = t[keep]
            x = np.asarray(x)[keep]
            y = np.asarray(y)[keep]
            p = np.asarray(p)[keep]
        else:
            n_dropped = 0
    if t.size == 0:
        x = np.asarray(x)
        y = np.asarray(y)
        p = np.asarray(p)

    p = polarity_01_to_signed(p)
    batch = sort_events_stable(
        EventBatch(
            x=torch.from_numpy(x.astype(np.uint16)),
            y=torch.from_numpy(y.astype(np.uint16)),
            t=torch.from_numpy(t.astype(np.float64)),
            p=torch.from_numpy(p.astype(np.int8)),
        )
    )
    errs = validate_events(batch, width, height, start_time, end_time)
    if errs:
        raise RuntimeError(
            f"v2e convert validation failed (dropped_out_of_window={n_dropped}): {errs}"
        )

    meta = EventStreamMetadata(
        width=width,
        height=height,
        start_time=start_time,
        end_time=end_time,
        method="frame_v2e",
        scene_name=scene_name,
        checkpoint=checkpoint,
        contrast_positive=contrast_positive,
        contrast_negative=contrast_negative,
        config_hash=config_hash(v2e_params or {}),
        git_commit=try_git_commit(),
        extras={"v2e_params": v2e_params or {}, "time_unit": unit if t.size or True else unit, "n_dropped_out_of_window": int(n_dropped)},
    )
    with EventWriter(out_h5, meta) as w:
        w.append(batch)
    return len(batch)
