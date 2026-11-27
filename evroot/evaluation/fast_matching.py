"""Fast maximum-cardinality event matching for large (full-resolution) streams.

Same matching problem as ``event_matching.match_events(..., protocol='maximum_v2')`` (events
match only within the same (x, y, polarity) key and |dt| <= tolerance; each event at most
once), restricted to what is needed for counts: the number of matched pairs.  On a line with a
symmetric tolerance window, scanning events in time order and matching each new event with
the EARLIEST still-valid unmatched event of the other stream gives a maximum-cardinality
matching (classical interval-scheduling exchange argument), so the count equals the
maximum_v2 count; tests/event_sim/test_paper_r7.py checks this against match_events.
One linear pass over the merged, (key, t)-sorted streams.
"""
from __future__ import annotations

from collections import deque

import numpy as np


def _arrays(ev):
    if hasattr(ev, 'x'):
        g = lambda v: v.detach().cpu().numpy() if hasattr(v, 'detach') else np.asarray(v)
        return g(ev.x).astype(np.int64), g(ev.y).astype(np.int64), g(ev.t).astype(np.float64), g(ev.p).astype(np.int64)
    return tuple(np.asarray(ev[k]).astype(np.float64 if k == 't' else np.int64) for k in ('x', 'y', 't', 'p'))


def match_count(pred, ref, tolerance: float, width: int = 1 << 16) -> int:
    px, py, pt, pp = _arrays(pred); rx, ry, rt, rp = _arrays(ref)
    if len(pt) == 0 or len(rt) == 0:
        return 0
    key = np.concatenate([(py * width + px) * 2 + (pp > 0), (ry * width + rx) * 2 + (rp > 0)])
    t = np.concatenate([pt, rt]); src = np.concatenate([np.zeros(len(pt), np.int8), np.ones(len(rt), np.int8)])
    order = np.lexsort((src, t, key))          # ties: prediction first (irrelevant for the count)
    key, t, src = key[order].tolist(), t[order].tolist(), src[order].tolist()
    n = 0; cur = None; q = (deque(), deque())
    for k, ti, s in zip(key, t, src):
        if k != cur:
            cur = k; q = (deque(), deque())
        other = q[1 - s]
        while other and ti - other[0] > tolerance:
            other.popleft()
        if other:
            other.popleft(); n += 1
        else:
            q[s].append(ti)
    return n


def match_scores(pred, ref, tolerance: float) -> dict:
    n_pred = len(_arrays(pred)[2]); n_ref = len(_arrays(ref)[2])
    m = match_count(pred, ref, tolerance)
    p = m / n_pred if n_pred else (1.0 if n_ref == 0 else 0.0)
    r = m / n_ref if n_ref else (1.0 if n_pred == 0 else 0.0)
    return dict(n_pred=n_pred, n_ref=n_ref, n_matched=m, precision=p, recall=r,
                f1=(2 * p * r / (p + r) if p + r else 0.0), tolerance=float(tolerance))


def polarity_flip_fraction(ev, window_s: float = 2e-3, width: int = 1 << 16) -> float:
    """Fraction of consecutive same-pixel event pairs with OPPOSITE polarity closer than window_s.
    Over-shooting predictors (and sensor noise) produce such up-down pairs."""
    x, y, t, p = _arrays(ev)
    if len(t) < 2:
        return float('nan')
    k = y * width + x; o = np.lexsort((t, k)); k, t, p = k[o], t[o], p[o] > 0
    same = k[1:] == k[:-1]
    if not same.any():
        return float('nan')
    flip = same & (p[1:] != p[:-1]) & ((t[1:] - t[:-1]) < window_s)
    return float(flip.sum() / same.sum())
