"""Sim-to-real event optical flow on M3ED (round 6; replaces the depth task).

Why flow: the round-5 depth task failed its own control (an all-zero input beat
every event stream, and training on REAL events did not beat it), i.e. the
network only learned a depth prior.  Optical flow from an event voxel is the
canonical event task whose answer is carried by event timing.

Ground truth (static world, standard for driving data without scene flow):
LiDAR depth at t-W (z-buffered global map, the same targets as the depth task)
is back-projected through the GT event-camera pose at t-W, moved to the pose at
t and re-projected.  The flow is in native sensor pixels of the ROI; pixels
without a LiDAR target are invalid (masked out of loss and metrics).
Input: voxel of the events in [t-W, t] (bilinear in time, ``bins`` bins).
Every simulator gets the same segments, targets, network, initialisation,
iterations and seeds; only the event streams differ.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evroot.sim2real.depth import DepthUNet, deterministic, predict, voxel_grid  # noqa: F401


# ------------------------------------------------------------ ground truth ----
def flow_from_depth(depth_prev: torch.Tensor, w2c_prev: torch.Tensor, w2c_cur: torch.Tensor, K: torch.Tensor, roi,
                    *, near: float = 0.5):
    """Static-world flow of every ROI pixel centre with a depth target at t-W.

    depth_prev: [H,W] z-depth at t-W (0 = invalid); w2c_*: 4x4 world->camera; K: 3x3 of the
    full sensor (pixel index u covers [u, u+1) as in project_depth).  Returns (flow [2,H,W]
    float32 in pixels, valid [H,W] bool)."""
    d = depth_prev.double(); H, W = d.shape; x0, y0 = int(roi[0]), int(roi[1])
    K = K.double().to(d.device); A = w2c_prev.double().to(d.device); B = w2c_cur.double().to(d.device)
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float64, device=d.device),
                          torch.arange(W, dtype=torch.float64, device=d.device), indexing='ij')
    uc, vc = u + x0 + 0.5, v + y0 + 0.5
    Xc = torch.stack([(uc - K[0, 2]) / K[0, 0] * d, (vc - K[1, 2]) / K[1, 1] * d, d], -1)   # camera(t-W)
    Ainv = torch.linalg.inv(A)
    Xw = Xc @ Ainv[:3, :3].T + Ainv[:3, 3]
    Xn = Xw @ B[:3, :3].T + B[:3, 3]
    z = Xn[..., 2]
    valid = (d > 0) & (z > near)
    zs = torch.where(valid, z, torch.ones_like(z))
    u2 = K[0, 0] * Xn[..., 0] / zs + K[0, 2]; v2 = K[1, 1] * Xn[..., 1] / zs + K[1, 2]
    flow = torch.stack([u2 - uc, v2 - vc], 0)
    flow = torch.where(valid[None], flow, torch.zeros_like(flow))
    return flow.float(), valid


# ------------------------------------------------------------------ model ----
class FlowUNet(DepthUNet):
    """Same 4-level U-Net as the depth task with a 2-channel (u, v) head, zero-initialised."""
    def __init__(self, bins: int = 10, width: int = 32):
        super().__init__(bins, width)
        self.head = nn.Conv2d(width, 2, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)


def epe_loss(pred: torch.Tensor, flow: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if not valid.any():
        return pred.sum() * 0
    e = torch.linalg.vector_norm(pred - flow, dim=1)
    return e[valid].mean()


@torch.no_grad()
def flow_metrics(pred: torch.Tensor, flow: torch.Tensor, valid: torch.Tensor) -> Dict[str, float]:
    """pred/flow [N,2,H,W], valid [N,H,W].  EPE, fraction >3 px, KITTI outlier
    (EPE > 3 px and > 5 % of |gt|); gt_mag = mean |gt| (= EPE of a zero prediction)."""
    e = torch.linalg.vector_norm((pred - flow).double(), dim=1)[valid]
    g = torch.linalg.vector_norm(flow.double(), dim=1)[valid]
    if e.numel() == 0:
        return dict(epe=float('nan'), px3=float('nan'), outlier=float('nan'), gt_mag=float('nan'), pixels=0)
    return dict(epe=float(e.mean()), px1=float((e > 1).double().mean()), px3=float((e > 3).double().mean()),
                outlier=float(((e > 3) & (e > 0.05 * g)).double().mean()), gt_mag=float(g.mean()), pixels=int(e.numel()))


@torch.no_grad()
def predict_flow(net, voxels, device, batch: int = 16):
    out = []
    for i in range(0, len(voxels), batch):
        out.append(net(voxels[i:i + batch].to(device).float()).cpu())
    return torch.cat(out)


@torch.no_grad()
def evaluate_flow(net, voxels, flows, valid, device) -> Dict[str, object]:
    keep = valid.flatten(1).any(1)
    P = predict_flow(net, voxels[keep], device)
    G = flows[keep].float(); M = valid[keep]
    per = [flow_metrics(p[None], g[None], m[None]) for p, g, m in zip(P, G, M)]
    return dict(pooled=flow_metrics(P, G, M), frame_mean={k: float(np.mean([f[k] for f in per])) for k in ('epe', 'px3', 'outlier')},
                samples=int(keep.sum()))


@dataclass
class FlowTrainConfig:
    iterations: int = 8000
    batch: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    width: int = 32
    seed: int = 0
    val_every: int = 500
    checkpoint_every: int = 500


def train_flow_resumable(tv, tf, tm, vv, vf, vm, cfg: FlowTrainConfig, device, run_dir: Path, log=print) -> Dict:
    """Checkpointed training (model/optimiser/scheduler/RNG) with simulated-validation
    selection (lowest val EPE -> best.pt); resumes from run_dir/last.pt."""
    run_dir.mkdir(parents=True, exist_ok=True)
    deterministic(cfg.seed)
    net = FlowUNet(tv.shape[1], cfg.width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.iterations, pct_start=0.1)
    usable = torch.nonzero(tm.flatten(1).any(1)).flatten().tolist()
    rng = random.Random(cfg.seed)
    state = dict(it=0, history=[], val=[], best=None)
    last = run_dir / 'last.pt'
    if last.is_file():
        ck = torch.load(last, map_location='cpu', weights_only=False)
        if ck['config'] != vars(cfg):
            raise RuntimeError(f'{last}: checkpoint was written with a different FlowTrainConfig')
        net.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler'])
        rng.setstate(ck['py_rng']); torch.set_rng_state(ck['torch_rng'])
        if torch.cuda.is_available() and ck.get('cuda_rng') is not None: torch.cuda.set_rng_state(ck['cuda_rng'])
        state = ck['state']; log(f'[sim2real-flow] resumed at it {state["it"]}')

    def save(path):
        tmp = path.with_suffix('.tmp')
        torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(), py_rng=rng.getstate(),
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                        state=state, config=vars(cfg)), tmp)
        tmp.replace(path)

    net.train()
    for it in range(state['it'] + 1, cfg.iterations + 1):
        idx = [usable[rng.randrange(len(usable))] for _ in range(cfg.batch)]
        v = tv[idx].float(); f = tf[idx].float(); m = tm[idx].clone()
        flip = torch.rand(len(idx)) < 0.5            # horizontal flip: mirror the image and negate u
        v[flip] = v[flip].flip(-1); f[flip] = f[flip].flip(-1); m[flip] = m[flip].flip(-1); f[flip, 0] = -f[flip, 0]
        loss = epe_loss(net(v.to(device)), f.to(device), m.to(device))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        state['history'].append(loss.item()); state['it'] = it
        if it == 1 or it % 250 == 0 or it == cfg.iterations:
            log(f'[sim2real-flow] it {it}/{cfg.iterations} epe {np.mean(state["history"][-250:]):.3f}')
        if it % cfg.val_every == 0 or it == cfg.iterations:
            net.eval(); r = evaluate_flow(net, vv, vf, vm, device); net.train()
            state['val'].append(dict(it=it, epe=r['pooled']['epe'], px3=r['pooled']['px3']))
            log(f'[sim2real-flow] val it {it}: epe {r["pooled"]["epe"]:.3f} >3px {r["pooled"]["px3"]:.4f}')
            if state['best'] is None or r['pooled']['epe'] < state['best']['epe']:
                state['best'] = dict(it=it, epe=r['pooled']['epe']); save(run_dir / 'best.pt')
        if it % cfg.checkpoint_every == 0 or it == cfg.iterations:
            save(last)
    net.eval()
    return state


def load_flow_net(path: Path, bins: int, width: int, device) -> FlowUNet:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    net = FlowUNet(bins, width).to(device); net.load_state_dict(ck['model']); net.eval()
    return net
