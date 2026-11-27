"""TIDES event generator (paper Eqs. 16-18), re-implemented.

Per step [t0, t0+dt] and pixel, with S = L (identity front end, the paper default):
  linear (Eq. 16-17):   S(t0+d) = S0 + S0' d;  candidate d+ = (Sref+C+ - S0)/S0' if S0'>0,
                        d- = (Sref-C- - S0)/S0' if S0'<0; accept d in (0, dt]; emit the earliest,
                        update Sref by +-C, repeat on (t*, t0+dt] up to n_max events/pixel/step.
  quadratic (option):   S(t0+d) = S0 + S0' d + a d^2 with a = (S1 - S0 - S0' dt)/dt^2 (uses the
                        next render S1); emit the smallest positive root in (prev, dt] against
                        either threshold, repeat.
Step schedule:
  fixed:      dt = base_dt  (the "10x query schedule" of the paper for M3ED: base_dt = 1/(10 f_cam))
  adaptive:   dt = base_dt * kappa(R),  R = quantile_q of the per-pixel risk
              r = clip(w_b (1 - norm(b)) + w_c norm(c) + w_a norm(|alpha'|), 0, 1)   (Eq. 18)
              with b = alpha (accumulated blending mass), c = contributor count,
              norm(x) = x / (x + median_nonzero(x)), kappa(R) = 1 - (1 - kappa_min) R.
Emission gate: no event where b < b_min (paper: "events are suppressed when b < b_min").
  gate_mode='start' (round 6): b evaluated at the step start only.
  gate_mode='either' (round 7): b >= b_min at the step start OR end.  The paper does not say when b
  is evaluated; 'start' suppresses every event of a surface entering an empty pixel (actor_only).
Catch-up (round 7, option, linear model only): crossings that the linear prediction S0 + S0' d
  missed but that the next render S1 reveals (|S1 - Sref| >= C after the step) are emitted with
  linear interpolation between (t0, S0) and (t0 + h, S1), as a frame-driven simulator would.
Values the paper leaves unspecified (weights, kappa, b_min, n_max, quantile) are documented
defaults below and are fixed before any experiment.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict
from typing import Callable, Optional

import torch


@dataclass
class TidesConfig:
    contrast_positive: float = 0.2
    contrast_negative: float = 0.2
    model: str = 'linear'             # linear | quadratic
    schedule: str = 'fixed'           # fixed | adaptive
    base_dt: float = 4e-3
    kappa_min: float = 0.1            # adaptive: smallest step = kappa_min * base_dt
    risk_weights: tuple = (1 / 3, 1 / 3, 1 / 3)   # (w_b, w_c, w_alpha)
    risk_quantile: float = 0.99
    b_min: float = 1e-3
    n_max: int = 64
    reference_dt: float = 5e-4        # Q normalisation (full-frame renders per 0.5 ms), as in EvRoot
    gate_mode: str = 'start'          # start | either   (see module docstring)
    catch_up: bool = False            # linear model: emit crossings revealed by the next render


def _norm(x):
    nz = x[x > 0]
    ref = nz.median() if nz.numel() else torch.ones((), device=x.device, dtype=x.dtype)
    return x / (x + ref)


def risk(out, w):
    b = out.alpha.double().clamp(0, 1)
    c = out.contributor_count.double()
    a = out.dalpha_dt.double().abs()
    return (w[0] * (1 - b) + w[1] * _norm(c) + w[2] * _norm(a)).clamp(0, 1)   # b already in [0,1]


def _emit_linear(S0, D0, ref, h, cfg, t0, gate):
    """All linear-model crossings in (0, h]; returns list of (idx, t, p) and the new reference."""
    xs, ts, ps = [], [], []
    ref = ref.clone()
    up = (D0 > 0) & gate
    dn = (D0 < 0) & gate
    S1 = S0 + D0 * h
    for k in range(cfg.n_max):
        tgt_up = ref + cfg.contrast_positive
        tgt_dn = ref - cfg.contrast_negative
        fire_up = up & (S1 >= tgt_up)
        fire_dn = dn & (S1 <= tgt_dn)
        fire = fire_up | fire_dn
        if not bool(fire.any()):
            break
        tgt = torch.where(fire_up, tgt_up, tgt_dn)
        d = (tgt - S0) / torch.where(fire, D0, torch.ones_like(D0))
        idx = torch.nonzero(fire).flatten()
        xs.append(idx); ts.append(t0 + d[idx].clamp(0, h)); ps.append(torch.where(fire_up[idx], 1, -1).to(torch.int8))
        ref = torch.where(fire, tgt, ref)
    return xs, ts, ps, ref


def _catch_up(S0, S1, ref, h, cfg, t0, gate):
    """Crossings still pending after the linear step, placed by linear interpolation S0 -> S1."""
    xs, ts, ps = [], [], []
    ref = ref.clone()
    dS = S1 - S0
    for k in range(cfg.n_max):
        up = gate & (S1 >= ref + cfg.contrast_positive)
        dn = gate & (S1 <= ref - cfg.contrast_negative)
        fire = up | dn
        if not bool(fire.any()):
            break
        tgt = torch.where(up, ref + cfg.contrast_positive, ref - cfg.contrast_negative)
        u = ((tgt - S0) / torch.where(dS.abs() > 1e-300, dS, torch.ones_like(dS))).clamp(0, 1)
        idx = torch.nonzero(fire).flatten()
        xs.append(idx); ts.append(t0 + u[idx] * h); ps.append(torch.where(up[idx], 1, -1).to(torch.int8))
        ref = torch.where(fire, tgt, ref)
    return xs, ts, ps, ref


def _emit_quadratic(S0, D0, S1, ref, h, cfg, t0, gate):
    a = (S1 - S0 - D0 * h) / (h * h)
    xs, ts, ps = [], [], []
    ref = ref.clone()
    prev = torch.zeros_like(S0)
    active = gate.clone()
    for k in range(cfg.n_max):
        best = torch.full_like(S0, math.inf); pol = torch.zeros_like(S0)
        for sign, C in ((1.0, cfg.contrast_positive), (-1.0, cfg.contrast_negative)):
            c0 = S0 - (ref + sign * C)                      # a d^2 + D0 d + c0 = 0
            lin = a.abs() < 1e-12
            disc = D0 * D0 - 4 * a * c0
            sq = disc.clamp_min(0).sqrt()
            safe_a = torch.where(lin, torch.ones_like(a), a)
            r1 = (-D0 - sq) / (2 * safe_a); r2 = (-D0 + sq) / (2 * safe_a)
            rl = -c0 / torch.where(D0 == 0, torch.full_like(D0, math.inf), D0)
            cands = [torch.where(lin, rl, r1), torch.where(lin, rl, r2)]
            for r in cands:
                ok = (disc >= 0) | lin
                ok &= (r > prev + 1e-15) & (r <= h) & torch.isfinite(r)
                better = ok & (r < best)
                best = torch.where(better, r, best); pol = torch.where(better, torch.full_like(pol, sign), pol)
        fire = active & torch.isfinite(best)
        if not bool(fire.any()):
            break
        idx = torch.nonzero(fire).flatten()
        xs.append(idx); ts.append(t0 + best[idx]); ps.append(torch.where(pol[idx] > 0, 1, -1).to(torch.int8))
        ref = torch.where(fire, ref + pol * torch.where(pol > 0, torch.full_like(ref, cfg.contrast_positive),
                                                         torch.full_like(ref, cfg.contrast_negative)), ref)
        prev = torch.where(fire, best, prev)
        active = fire
    return xs, ts, ps, ref


@torch.no_grad()
def simulate_tides(render: Callable, *, start: float, end: float, cfg: TidesConfig,
                   initial_reference: Optional[torch.Tensor] = None):
    """render(t) -> object with log_luminance, dlog_luminance_dt, alpha, dalpha_dt, contributor_count ([H,W]).
    Returns (x, y, t, p) tensors on CPU and a diagnostics dict."""
    t_wall = time.perf_counter()
    out0 = render(start)
    H, W = out0.log_luminance.shape
    S0 = out0.log_luminance.double().reshape(-1); D0 = out0.dlog_luminance_dt.double().reshape(-1)
    ref = (initial_reference.double().reshape(-1).to(S0.device) if initial_reference is not None else S0.clone())
    queries = 1; steps = 0; xs, ts, ps = [], [], []
    t0 = start; dts = []
    eps_t = 1e-9                      # 1 ns: no degenerate trailing step from floating-point accumulation
    while end - t0 > eps_t:
        dt = cfg.base_dt
        if cfg.schedule == 'adaptive':
            r = risk(out0, cfg.risk_weights).reshape(-1)
            R = float(torch.quantile(r.float(), cfg.risk_quantile)) if r.numel() > 1 else float(r)
            dt = cfg.base_dt * (1 - (1 - cfg.kappa_min) * R)
        h = end - t0 if end - t0 <= dt + eps_t else dt; dts.append(h)
        out1 = render(t0 + h); queries += 1
        gate = out0.alpha.double().reshape(-1) >= cfg.b_min
        if cfg.gate_mode == 'either':
            gate = gate | (out1.alpha.double().reshape(-1) >= cfg.b_min)
        elif cfg.gate_mode != 'start':
            raise ValueError(cfg.gate_mode)
        S1 = out1.log_luminance.double().reshape(-1)
        if cfg.model == 'quadratic':
            ex, et, ep, ref = _emit_quadratic(S0, D0, S1, ref, h, cfg, t0, gate)
        else:
            ex, et, ep, ref = _emit_linear(S0, D0, ref, h, cfg, t0, gate)
            if cfg.catch_up:
                cx, ct, cp, ref = _catch_up(S0, S1, ref, h, cfg, t0, gate)
                ex += cx; et += ct; ep += cp
        xs += ex; ts += et; ps += ep
        t0 += h; steps += 1
        out0 = out1; S0 = S1; D0 = out1.dlog_luminance_dt.double().reshape(-1)
    if xs:
        idx = torch.cat(xs); t = torch.cat(ts); p = torch.cat(ps)
        order = torch.argsort(t, stable=True); idx, t, p = idx[order], t[order], p[order]
    else:
        idx = torch.zeros(0, dtype=torch.long, device=S0.device); t = torch.zeros(0, dtype=torch.float64, device=S0.device)
        p = torch.zeros(0, dtype=torch.int8, device=S0.device)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    x = (idx % W).int().cpu(); y = (idx // W).int().cpu()
    diag = dict(queries=queries, steps=steps, min_dt=min(dts) if dts else None, mean_dt=sum(dts) / len(dts) if dts else None,
                total_Q=queries / ((end - start) / cfg.reference_dt), wall_seconds=time.perf_counter() - t_wall,
                config=asdict(cfg), events=int(len(t)))
    return x, y, t.cpu(), p.cpu(), diag
