#!/usr/bin/env python3
"""Visualize an EvRoot event stream (events.h5): a polarity count map and an accumulation video.

  python tools/visualize_events.py outputs/quick_start/032/events.h5 --window-ms 5
Red = positive, blue = negative events.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evroot.io.event_reader import read_events  # noqa: E402


def frame(x, y, p, w, h, scale=None):
    pos = np.bincount(y[p > 0].astype(np.int64) * w + x[p > 0], minlength=w * h).reshape(h, w).astype(np.float32)
    neg = np.bincount(y[p < 0].astype(np.int64) * w + x[p < 0], minlength=w * h).reshape(h, w).astype(np.float32)
    s = scale or max(np.percentile(np.maximum(pos, neg)[np.maximum(pos, neg) > 0], 99) if (pos + neg).any() else 1.0, 1.0)
    img = np.full((h, w, 3), 255, np.float32)            # white background
    a_pos = np.clip(pos / s, 0, 1)[..., None]; a_neg = np.clip(neg / s, 0, 1)[..., None]
    img = img * (1 - a_pos) + np.array([220, 40, 40]) * a_pos
    img = img * (1 - a_neg) + np.array([40, 80, 220]) * a_neg
    return img.astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('events', type=Path)
    ap.add_argument('--out-dir', type=Path, default=None)
    ap.add_argument('--window-ms', type=float, default=5.0, help='accumulation window per video frame')
    ap.add_argument('--fps', type=float, default=20.0)
    a = ap.parse_args()
    out = a.out_dir or a.events.parent; out.mkdir(parents=True, exist_ok=True)
    batch, attrs = read_events(a.events)
    w, h = int(attrs['width']), int(attrs['height'])
    t0, t1 = float(attrs['start_time']), float(attrs['end_time'])
    x, y, t, p = (getattr(batch, k).numpy() for k in ('x', 'y', 't', 'p'))
    x = x.astype(np.int64); y = y.astype(np.int64)
    if len(t) and np.any(np.diff(t) < 0):
        o = np.argsort(t, kind='stable'); x, y, t, p = x[o], y[o], t[o], p[o]
    import imageio.v2 as imageio
    imageio.imwrite(out / 'count_map.png', frame(x, y, p, w, h))
    win = a.window_ms * 1e-3
    edges = np.arange(t0, t1 + 1e-12, win)
    idx = np.searchsorted(t, edges)
    with imageio.get_writer(out / 'events.mp4', fps=a.fps, macro_block_size=1) as wr:
        for i in range(len(edges) - 1):
            s = slice(idx[i], idx[i + 1])
            wr.append_data(frame(x[s], y[s], p[s], w, h, scale=3.0))
    print(f'{len(t)} events in [{t0:.3f}, {t1:.3f}] s at {w}x{h} '
          f'({(p > 0).mean() if len(p) else 0:.1%} positive) -> {out / "count_map.png"}, {out / "events.mp4"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
