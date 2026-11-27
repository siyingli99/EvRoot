"""Distribution metrics for simulated streams against a real event sensor."""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch

from evroot.sensor.event_state import EventBatch


def _count_map(events: EventBatch, width: int, height: int) -> torch.Tensor:
    out = torch.zeros((2, height, width), dtype=torch.float64)
    if len(events):
        channel = (events.p > 0).long()
        flat = channel * width * height + events.y.long() * width + events.x.long()
        out.view(-1).scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float64))
    return out


def _voxel(events: EventBatch, width: int, height: int, bins: int, start: float, end: float) -> torch.Tensor:
    out = torch.zeros((2, bins, height, width), dtype=torch.float64)
    if len(events):
        b = torch.floor((events.t - start) / max(end - start, 1e-12) * bins).long().clamp(0, bins - 1)
        c = (events.p > 0).long()
        flat = ((c * bins + b) * height + events.y.long()) * width + events.x.long()
        out.view(-1).scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float64))
    return out


def _similarity(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    av, bv = a.reshape(-1), b.reshape(-1)
    denom = float(av.abs().sum() + bv.abs().sum())
    nl1 = float((av - bv).abs().sum()) / max(denom, 1e-12)
    cosine = float(torch.dot(av, bv) / (av.norm() * bv.norm()).clamp_min(1e-12))
    return {"normalized_l1": nl1, "cosine": cosine}


def _js_divergence(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).double() + 1e-12
    b = b.reshape(-1).double() + 1e-12
    a, b = a / a.sum(), b / b.sum()
    m = 0.5 * (a + b)
    return float(0.5 * torch.sum(a * torch.log2(a / m)) + 0.5 * torch.sum(b * torch.log2(b / m)))


def _time_surface(events: EventBatch, width: int, height: int, end: float, tau: float) -> torch.Tensor:
    last = torch.full((2, height, width), -math.inf, dtype=torch.float64)
    if len(events):
        c = (events.p > 0).long()
        flat = c * width * height + events.y.long() * width + events.x.long()
        last.view(-1).scatter_reduce_(0, flat, events.t.double(), reduce="amax", include_self=True)
    surface = torch.zeros_like(last)
    valid = torch.isfinite(last)
    surface[valid] = torch.exp(-(float(end) - last[valid]).clamp_min(0.0) / max(tau, 1e-12))
    return surface


def _pixel_isi(events: EventBatch, width: int) -> np.ndarray:
    """Intervals at the same pixel AND polarity, independent of file ordering."""
    if len(events) < 2:
        return np.asarray([], dtype=np.float64)
    group = ((events.y.long()*width+events.x.long())*2+(events.p > 0).long()).cpu().numpy()
    times = events.t.double().cpu().numpy()
    order = np.lexsort((times, group))
    delta = np.diff(times[order])
    return delta[np.diff(group[order]) == 0]


def evaluate_real_events(
    prediction: EventBatch,
    reference: EventBatch,
    *,
    width: int,
    height: int,
    start: float,
    end: float,
    voxel_bins: int = 10,
    time_surface_tau: float = 0.03,
) -> Dict[str, object]:
    """Evaluate representations robust to real-sensor noise and missed events."""
    pred_map, ref_map = _count_map(prediction, width, height), _count_map(reference, width, height)
    pred_vox = _voxel(prediction, width, height, voxel_bins, start, end)
    ref_vox = _voxel(reference, width, height, voxel_bins, start, end)
    pred_ts = _time_surface(prediction, width, height, end, time_surface_tau)
    ref_ts = _time_surface(reference, width, height, end, time_surface_tau)
    npred, nref = len(prediction), len(reference)
    pred_pos = float((prediction.p > 0).float().mean()) if npred else 0.0
    ref_pos = float((reference.p > 0).float().mean()) if nref else 0.0
    duration = max(end - start, 1e-12)
    pred_dt = np.diff(prediction.t.detach().cpu().numpy()) if npred > 1 else np.asarray([])
    ref_dt = np.diff(reference.t.detach().cpu().numpy()) if nref > 1 else np.asarray([])
    quantiles = [0.5, 0.9, 0.99]
    pred_isi, ref_isi = _pixel_isi(prediction, width), _pixel_isi(reference, width)
    multiscale = {}
    for factor in (1, 2, 4, 8):
        def pool(value):
            # Sum counts AFTER event generation on both sides.
            return torch.nn.functional.avg_pool2d(value.unsqueeze(0), factor,
                ceil_mode=True, divisor_override=1).squeeze(0) if factor > 1 else value
        multiscale[str(factor)] = _similarity(pool(pred_map), pool(ref_map))
    from evroot.evaluation.timing_structure import timing_structure_metrics
    timing = timing_structure_metrics(prediction, reference, width=width, height=height, start=start, end=end)
    return {
        "timing_structure": timing,
        "prediction_events": npred,
        "reference_events": nref,
        "event_count_relative_error": abs(npred - nref) / max(nref, 1),
        "prediction_event_rate": npred / duration,
        "reference_event_rate": nref / duration,
        "positive_ratio_prediction": pred_pos,
        "positive_ratio_reference": ref_pos,
        "positive_ratio_absolute_error": abs(pred_pos - ref_pos),
        "count_map": _similarity(pred_map, ref_map),
        "voxel_grid": _similarity(pred_vox, ref_vox),
        "time_surface": _similarity(pred_ts, ref_ts),
        "spatial_density_js_bits": _js_divergence(pred_map.sum(0), ref_map.sum(0)),
        "count_map_multiscale": multiscale,
        "per_pixel_same_polarity_isi_quantiles_s": {
            "prediction": {str(q): float(np.quantile(pred_isi, q)) if pred_isi.size else None for q in quantiles},
            "reference": {str(q): float(np.quantile(ref_isi, q)) if ref_isi.size else None for q in quantiles},
        },
        "interarrival_quantiles_s": {
            "prediction": {str(q): float(np.quantile(pred_dt, q)) if pred_dt.size else None for q in quantiles},
            "reference": {str(q): float(np.quantile(ref_dt, q)) if ref_dt.size else None for q in quantiles},
        },
    }
