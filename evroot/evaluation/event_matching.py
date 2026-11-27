"""1-1 event matching by (x, y, polarity) with nearest timestamp."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from evroot.sensor.event_state import EventBatch


def _to_numpy_batch(batch: EventBatch | Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(batch, EventBatch):
        x = batch.x.detach().cpu().numpy().astype(np.int64)
        y = batch.y.detach().cpu().numpy().astype(np.int64)
        t = batch.t.detach().cpu().numpy().astype(np.float64)
        p = batch.p.detach().cpu().numpy().astype(np.int8)
    else:
        x = np.asarray(batch["x"]).astype(np.int64)
        y = np.asarray(batch["y"]).astype(np.int64)
        t = np.asarray(batch["t"]).astype(np.float64)
        p = np.asarray(batch["p"]).astype(np.int8)
    return x, y, t, p


def match_events(
    pred: EventBatch | Dict[str, Any],
    ref: EventBatch | Dict[str, Any],
    *,
    time_tolerance: float,
    protocol: str = "maximum_v2",
    return_assignment: bool = False,
) -> Dict[str, Any]:
    """Match prediction events to reference events.

    ``protocol='greedy_v1'`` is the historical nearest-|dt| greedy matcher.
    ``protocol='maximum_v2'`` is maximum-cardinality matching within tolerance.
    Neither changes ``time_tolerance``. Historical JSON must keep its protocol tag.
    """
    if protocol not in ("greedy_v1", "maximum_v2"):
        raise ValueError(f"unknown matcher protocol {protocol!r}")
    px, py, pt, pp = _to_numpy_batch(pred)
    rx, ry, rt, rp = _to_numpy_batch(ref)
    n_pred, n_ref = int(pt.size), int(rt.size)

    empty = {
        "n_pred": n_pred,
        "n_ref": n_ref,
        "n_matched": 0,
        "precision": 1.0 if n_pred == 0 and n_ref == 0 else 0.0,
        "recall": 1.0 if n_pred == 0 and n_ref == 0 else 0.0,
        "f1": 1.0 if n_pred == 0 and n_ref == 0 else 0.0,
        "timestamp_mae": 0.0 if n_pred == 0 and n_ref == 0 else float("nan"),
        "timestamp_median": 0.0 if n_pred == 0 and n_ref == 0 else float("nan"),
        "timestamp_p95": 0.0 if n_pred == 0 and n_ref == 0 else float("nan"),
        "event_count_relative_error": 0.0 if n_ref == 0 and n_pred == 0 else abs(n_pred - n_ref) / max(n_ref, 1),
        "polarity_accuracy": 1.0 if n_pred == 0 and n_ref == 0 else 0.0,
        "polarity_accuracy_same_key": 1.0 if n_pred == 0 and n_ref == 0 else 0.0,
        "time_tolerance": float(time_tolerance),
        "matcher_version": protocol,
        "matcher_cost_policy": (
            "min_total_abs_dt" if protocol == "maximum_v2" else "greedy_nearest_dt"
        ),
    }
    if n_pred == 0 and n_ref == 0:
        return empty

    from collections import defaultdict

    def _assign(groups_p, groups_r, key_fn_note: str):
        used_p = np.zeros(n_pred, dtype=bool)
        used_r = np.zeros(n_ref, dtype=bool)
        dts = []
        n = 0
        pol_ok = 0
        keys = set(groups_p) | set(groups_r)
        for key in keys:
            pi = groups_p.get(key, [])
            ri = groups_r.get(key, [])
            if not pi or not ri:
                continue
            if protocol == "greedy_v1":
                pairs = _greedy_pairs(pi, ri, pt, rt, time_tolerance)
            else:
                pairs = _maximum_pairs(pi, ri, pt, rt, time_tolerance)
            for dt, a, b in pairs:
                if used_p[a] or used_r[b]:
                    continue
                used_p[a] = True
                used_r[b] = True
                dts.append(dt)
                n += 1
                if int(pp[a]) == int(rp[b]):
                    pol_ok += 1
        return n, dts, pol_ok, used_p, used_r

    pred_groups: Dict[Tuple[int, int, int], list] = defaultdict(list)
    ref_groups: Dict[Tuple[int, int, int], list] = defaultdict(list)
    for i in range(n_pred):
        pred_groups[(int(px[i]), int(py[i]), int(pp[i]))].append(i)
    for i in range(n_ref):
        ref_groups[(int(rx[i]), int(ry[i]), int(rp[i]))].append(i)
    n_matched, matched_dts, _, used_p, used_r = _assign(pred_groups, ref_groups, "xyp")

    pred_xy: Dict[Tuple[int, int], list] = defaultdict(list)
    ref_xy: Dict[Tuple[int, int], list] = defaultdict(list)
    for i in range(n_pred):
        pred_xy[(int(px[i]), int(py[i]))].append(i)
    for i in range(n_ref):
        ref_xy[(int(rx[i]), int(ry[i]))].append(i)
    n_spatial, _, pol_ok, _, _ = _assign(pred_xy, ref_xy, "xy")
    if n_spatial > 0:
        polarity_accuracy = float(pol_ok) / float(n_spatial)
    elif n_pred == 0 and n_ref == 0:
        polarity_accuracy = 1.0
    else:
        polarity_accuracy = 0.0

    precision = n_matched / max(n_pred, 1)
    recall = n_matched / max(n_ref, 1)
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    dts = np.asarray(matched_dts, dtype=np.float64) if matched_dts else np.zeros(0, dtype=np.float64)
    count_err = abs(n_pred - n_ref) / max(n_ref, 1)
    out = {
        "n_pred": n_pred,
        "n_ref": n_ref,
        "n_matched": n_matched,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "timestamp_mae": float(dts.mean()) if dts.size else float("nan"),
        "timestamp_median": float(np.median(dts)) if dts.size else float("nan"),
        "timestamp_p95": float(np.percentile(dts, 95)) if dts.size else float("nan"),
        "event_count_relative_error": float(count_err),
        "polarity_accuracy": float(polarity_accuracy),
        "polarity_accuracy_same_key": 1.0 if n_matched > 0 else (1.0 if n_pred == 0 and n_ref == 0 else 0.0),
        "n_spatial_matched": int(n_spatial),
        "time_tolerance": float(time_tolerance),
        "matcher_version": protocol,
        "matcher_cost_policy": (
            "min_total_abs_dt" if protocol == "maximum_v2" else "greedy_nearest_dt"
        ),
    }
    if return_assignment:
        out["pred_unmatched_index"] = np.flatnonzero(~used_p).astype(int).tolist()
        out["ref_unmatched_index"] = np.flatnonzero(~used_r).astype(int).tolist()
    return out


def _pair_candidates(pi, ri, pt, rt, tol):
    pairs = []
    for a in pi:
        for b in ri:
            dt = abs(float(pt[a] - rt[b]))
            if dt <= tol:
                pairs.append((dt, a, b))
    pairs.sort(key=lambda z: z[0])
    return pairs


def _greedy_pairs(pi, ri, pt, rt, tol):
    used_a = set()
    used_b = set()
    out = []
    for dt, a, b in _pair_candidates(pi, ri, pt, rt, tol):
        if a in used_a or b in used_b:
            continue
        used_a.add(a)
        used_b.add(b)
        out.append((dt, a, b))
    return out


def _maximum_pairs(pi, ri, pt, rt, tol):
    """Maximum-cardinality matching with minimum total |dt|.

    Cardinality is maximized first. Among those matchings, total absolute
    timestamp error is minimized by a line DP. Timestamp MAE/median/p95 from
    this protocol are therefore well-defined, not augmenting-path dependent.
    """
    pi = sorted(list(pi), key=lambda a: (float(pt[a]), int(a)))
    ri = sorted(list(ri), key=lambda b: (float(rt[b]), int(b)))
    n, m = len(pi), len(ri)
    if n == 0 or m == 0:
        return []
    inf = 1e300
    dp_n = [[0] * (m + 1) for _ in range(n + 1)]
    dp_c = [[0.0] * (m + 1) for _ in range(n + 1)]
    parent = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best_n, best_c, best_p = -1, inf, 0
            if i > 0:
                cand_n, cand_c = dp_n[i - 1][j], dp_c[i - 1][j]
                if cand_n > best_n or (cand_n == best_n and cand_c < best_c):
                    best_n, best_c, best_p = cand_n, cand_c, 1
            if j > 0:
                cand_n, cand_c = dp_n[i][j - 1], dp_c[i][j - 1]
                if cand_n > best_n or (cand_n == best_n and cand_c < best_c):
                    best_n, best_c, best_p = cand_n, cand_c, 2
            if i > 0 and j > 0:
                dt = abs(float(pt[pi[i - 1]]) - float(rt[ri[j - 1]]))
                if dt <= float(tol):
                    cand_n = dp_n[i - 1][j - 1] + 1
                    cand_c = dp_c[i - 1][j - 1] + dt
                    if cand_n > best_n or (cand_n == best_n and cand_c < best_c):
                        best_n, best_c, best_p = cand_n, cand_c, 3
            dp_n[i][j] = best_n
            dp_c[i][j] = best_c
            parent[i][j] = best_p
    out = []
    i, j = n, m
    while i > 0 or j > 0:
        step = parent[i][j]
        if step == 3:
            a, b = pi[i - 1], ri[j - 1]
            out.append((abs(float(pt[a]) - float(rt[b])), a, b))
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        elif step == 2:
            j -= 1
        else:
            break
    return out


def default_time_tolerance(dt_ref: float) -> float:
    return max(2.0 * float(dt_ref), 50e-6)
