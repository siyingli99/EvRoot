from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from evroot.evaluation.event_voxel import event_count_map
from evroot.io.event_reader import read_events


def visualize_count_map(events_h5: str | Path, out_png: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batch, attrs = read_events(events_h5)
    w, h = int(attrs["width"]), int(attrs["height"])
    pos = event_count_map(batch, w, h, polarity=1)
    neg = event_count_map(batch, w, h, polarity=-1)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    if pos.max() > 0:
        rgb[..., 0] = pos / pos.max()
    if neg.max() > 0:
        rgb[..., 2] = neg / neg.max()
    plt.imsave(out_png, np.clip(rgb, 0, 1))


def render_event_video(
    events_h5: str | Path,
    out_mp4: str | Path,
    window_s: float = 0.01,
    fps: float = 30.0,
) -> None:
    """Simple accumulation video (red=pos, blue=neg)."""
    import imageio.v2 as imageio

    batch, attrs = read_events(events_h5)
    w, h = int(attrs["width"]), int(attrs["height"])
    t0 = float(attrs["start_time"])
    t1 = float(attrs["end_time"])
    if batch.empty():
        writer = imageio.get_writer(out_mp4, fps=fps)
        writer.append_data(np.zeros((h, w, 3), dtype=np.uint8))
        writer.close()
        return
    t = batch.t.cpu().numpy()
    x = batch.x.cpu().numpy()
    y = batch.y.cpu().numpy()
    p = batch.p.cpu().numpy()
    writer = imageio.get_writer(out_mp4, fps=fps)
    cur = t0
    while cur < t1:
        m = (t >= cur) & (t < cur + window_s)
        frame = np.zeros((h, w, 3), dtype=np.float32)
        if m.any():
            xp, yp, pp = x[m], y[m], p[m]
            for xi, yi, pi in zip(xp, yp, pp):
                if pi > 0:
                    frame[yi, xi, 0] = 1.0
                else:
                    frame[yi, xi, 2] = 1.0
        writer.append_data((frame * 255).astype(np.uint8))
        cur += window_s
    writer.close()
