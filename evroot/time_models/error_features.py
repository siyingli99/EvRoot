"""Interval error features for time-model diagnosis / adaptive refinement."""
from __future__ import annotations

from typing import Dict

import math

import torch
from torch import Tensor


def compute_interval_error_features(
    L0: Tensor,
    Ld0: Tensor,
    L1: Tensor,
    Ld1: Tensor,
    h: float,
    contrast: float,
    *,
    include_summary: bool = True,
) -> Dict[str, Tensor]:
    """Normalized residual features (divide by contrast C).

    r_pred  = |L1 - L0 - h L̇0| / C
    r_curve = h |L̇1 - L̇0| / C
    r_trap  = |L1 - L0 - (h/2)(L̇0 + L̇1)| / C
    """
    C = float(contrast)
    h = float(h)
    r_pred = (L1 - L0 - h * Ld0).abs() / C
    r_curve = (h * (Ld1 - Ld0).abs()) / C
    r_trap = (L1 - L0 - 0.5 * h * (Ld0 + Ld1)).abs() / C
    stacked = torch.stack(
        [r_pred.reshape(-1), r_curve.reshape(-1), r_trap.reshape(-1)], dim=0
    )
    values = stacked.detach().float()
    # ``torch.quantile`` sorts every row.  The protocol needs one order
    # statistic, so two linear-time selections reproduce its default linear
    # interpolation exactly with much less scheduler overhead.
    position = (values.shape[1] - 1) * 0.999
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    q_lower = torch.kthvalue(values, lower + 1, dim=1).values
    if upper == lower:
        q999 = q_lower
    else:
        q_upper = torch.kthvalue(values, upper + 1, dim=1).values
        q999 = q_lower + (position - lower) * (q_upper - q_lower)
    result = {
        "r_pred": r_pred,
        "r_curve": r_curve,
        "r_trap": r_trap,
        "r_pred_q999": float(q999[0]),
        "r_curve_q999": float(q999[1]),
        "r_trap_q999": float(q999[2]),
    }
    if include_summary:
        result.update(
            {
                "r_pred_max": float(r_pred.max()),
                "r_curve_max": float(r_curve.max()),
                "r_trap_max": float(r_trap.max()),
                "r_pred_mean": float(r_pred.mean()),
                "r_curve_mean": float(r_curve.mean()),
                "r_trap_mean": float(r_trap.mean()),
            }
        )
    return result


def _quantile(x: Tensor, q: float) -> float:
    flat = x.detach().float().reshape(-1)
    if flat.numel() == 0:
        return float("nan")
    return float(torch.quantile(flat, q).item())


def accept_interval(
    features: Dict[str, Tensor],
    *,
    error_ratio: float,
    curve_ratio: float,
    visibility_change: bool = False,
    use_max: bool = False,
) -> bool:
    if visibility_change:
        return False
    # Protocol: q99.9 (not max) — max forces near-dense global splits
    if use_max:
        rp = float(features["r_pred_max"])
        rc = float(features["r_curve_max"])
        rt = float(features["r_trap_max"])
    else:
        rp = float(features["r_pred_q999"])
        rc = float(features["r_curve_q999"])
        rt = float(features.get("r_trap_q999", rp))
    return rp <= float(error_ratio) and rc <= float(curve_ratio) and rt <= float(error_ratio)
