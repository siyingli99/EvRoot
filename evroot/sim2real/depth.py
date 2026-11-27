"""Sim-to-real monocular event depth on M3ED.

One small U-Net per simulator is trained on that simulator's events rendered
from the same frozen 3DGS street reconstructions (training sequences), with
depth targets obtained by projecting the M3ED global LiDAR map through the GT
event-camera pose.  It is tested on REAL Prophesee events of a different
sequence against the same kind of LiDAR depth.  Every simulator gets the same
scenes, segments, targets, network, initialisation, iterations and seeds; only
the event streams differ.  This mirrors the sim-to-real protocol of TIDES
(arXiv:2606.02058) on a street-scene task whose input is timing sensitive.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------ LiDAR depth ----
def lidar_points_in_event_world(pcd_path: Path, data_h5: Path, max_points: int, cache: Optional[Path] = None) -> np.ndarray:
    """Global map points in the C0 (first event-camera pose) world used by the
    reconstructions (same transform as experiments/scripts/prepare_m3ed.py)."""
    if cache is not None and cache.is_file():
        return np.load(cache)
    import h5py
    from experiments.scripts.prepare_m3ed import _read_binary_pcd_xyz
    points_l0 = _read_binary_pcd_xyz(Path(pcd_path), max_points)
    with h5py.File(data_h5, 'r') as f:
        T = np.asarray(f['/ouster/calib/T_to_prophesee_left'], dtype=np.float64).reshape(4, 4)
    points = ((T[:3, :3] @ points_l0.T).T + T[:3, 3]).astype(np.float32)
    if cache is not None:
        import os
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.stem + f'.tmp{os.getpid()}.npy'); np.save(tmp, points); os.replace(tmp, cache)
    return points


def project_depth(points: torch.Tensor, world_to_camera: torch.Tensor, K: torch.Tensor, width: int, height: int,
                  roi, *, near: float = 0.5, far: float = 80.0, neighbourhood: int = 7, tolerance: float = 0.10) -> torch.Tensor:
    """Z-buffered LiDAR depth in the native sensor ROI (0 = no target).

    A global map seen through gaps leaks far points between near ones; a point
    is kept only when it is within ``tolerance`` (relative) of the nearest
    depth in its ``neighbourhood`` window (standard occlusion filtering)."""
    dev = points.device
    R = world_to_camera[:3, :3].to(dev, torch.float32); t = world_to_camera[:3, 3].to(dev, torch.float32)
    X = points @ R.T + t
    z = X[:, 2]; keep = (z > near) & (z < far)
    X = X[keep]; z = z[keep]
    K = K.to(dev, torch.float32)
    u = torch.floor(K[0, 0] * X[:, 0] / z + K[0, 2]).long(); v = torch.floor(K[1, 1] * X[:, 1] / z + K[1, 2]).long()
    x0, y0, w, h = (int(r) for r in roi)
    u = u - x0; v = v - y0
    m = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    depth = torch.full((h * w,), float('inf'), device=dev)
    depth.scatter_reduce_(0, (v[m] * w + u[m]), z[m], reduce='amin')
    depth = depth.view(h, w)
    nearest = -F.max_pool2d(-depth[None, None].nan_to_num(posinf=1e9), neighbourhood, 1, neighbourhood // 2)[0, 0]
    valid = torch.isfinite(depth) & (depth <= nearest * (1 + tolerance))
    return torch.where(valid, depth, torch.zeros_like(depth))


# ------------------------------------------------------------ event input ----
def voxel_grid(x, y, t, p, left: float, right: float, bins: int, height: int, width: int) -> torch.Tensor:
    """Bilinear-in-time voxel grid over [left, right) with nonzero normalisation."""
    t = np.asarray(t); a = int(np.searchsorted(t, left, side='left')); b = int(np.searchsorted(t, right, side='left'))
    out = torch.zeros(bins * height * width, dtype=torch.float32)
    if b > a:
        tt = torch.from_numpy(t[a:b].astype(np.float64)); xx = torch.from_numpy(np.asarray(x[a:b], np.int64))
        yy = torch.from_numpy(np.asarray(y[a:b], np.int64))
        pp = torch.from_numpy(np.where(np.asarray(p[a:b]) > 0, 1.0, -1.0).astype(np.float32))
        nt = (bins - 1) * (tt - left) / (right - left)
        lo = torch.floor(nt).long(); fr = (nt - lo).float()
        inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
        for off, wgt in ((0, 1.0 - fr), (1, fr)):
            k = lo + off; m = inside & (k >= 0) & (k < bins)
            out.index_add_(0, xx[m] + yy[m] * width + k[m] * width * height, pp[m] * wgt[m])
    v = out.view(bins, height, width)
    nz = v != 0
    if nz.any():
        vals = v[nz]; s = vals.std(unbiased=False)
        if float(s) > 1e-6:
            v = nz.float() * (v - vals.mean()) / s
    return v


@dataclass
class Sample:
    voxel: torch.Tensor   # [B,H,W]
    depth: torch.Tensor   # [H,W], 0 = invalid
    name: str


def build_samples(events: Dict[str, np.ndarray], depth: np.ndarray, times: np.ndarray, *, window_s: float,
                  bins: int, name: str) -> List[Sample]:
    order = np.argsort(events['t'], kind='stable')
    x, y, t, p = (np.asarray(events[k])[order] for k in ('x', 'y', 't', 'p'))
    H, W = depth.shape[1:]
    return [Sample(voxel_grid(x, y, t, p, float(tk) - window_s, float(tk), bins, H, W),
                   torch.from_numpy(depth[k].astype(np.float32)), f'{name}@{tk:.3f}') for k, tk in enumerate(times)]


# ------------------------------------------------------------------ model ----
class _Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU())

    def forward(self, x):
        return self.net(x)


class DepthUNet(nn.Module):
    """Small 4-level U-Net predicting log depth (metres)."""
    def __init__(self, bins: int = 5, width: int = 32):
        super().__init__()
        c = [width, width * 2, width * 4, width * 8]
        self.enc = nn.ModuleList([_Block(bins, c[0]), _Block(c[0], c[1]), _Block(c[1], c[2]), _Block(c[2], c[3])])
        self.mid = _Block(c[3], c[3])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[3], c[3], 2, 2), nn.ConvTranspose2d(c[3], c[2], 2, 2),
                                 nn.ConvTranspose2d(c[2], c[1], 2, 2), nn.ConvTranspose2d(c[1], c[0], 2, 2)])
        self.dec = nn.ModuleList([_Block(c[3] * 2, c[3]), _Block(c[2] * 2, c[2]), _Block(c[1] * 2, c[1]), _Block(c[0] * 2, c[0])])
        self.head = nn.Conv2d(c[0], 1, 1)
        nn.init.zeros_(self.head.weight); nn.init.constant_(self.head.bias, math.log(10.0))

    def forward(self, x):
        H, W = x.shape[-2:]; ph, pw = (-H) % 16, (-W) % 16
        x = F.pad(x, [0, pw, 0, ph]); skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2)); skips.append(x)
        x = self.mid(F.max_pool2d(x, 2))
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)[..., :H, :W]


def silog_loss(pred_log: torch.Tensor, depth: torch.Tensor, lam: float = 0.85) -> torch.Tensor:
    m = depth > 0
    if not m.any():
        return pred_log.sum() * 0
    d = pred_log[m] - torch.log(depth[m])
    return torch.sqrt(torch.clamp((d ** 2).mean() - lam * d.mean() ** 2, min=1e-8)) * 10.0


@torch.no_grad()
def depth_metrics(pred_log: torch.Tensor, depth: torch.Tensor, *, median_scale: bool = False) -> Dict[str, float]:
    m = depth > 0
    gt = depth[m].double(); pr = torch.exp(pred_log[m].double())
    if median_scale:
        pr = pr * (gt.median() / pr.median())
    ratio = torch.maximum(pr / gt, gt / pr); d = torch.log(pr) - torch.log(gt)
    return dict(abs_rel=float(((pr - gt).abs() / gt).mean()), sq_rel=float(((pr - gt) ** 2 / gt).mean()),
                rmse=float(torch.sqrt(((pr - gt) ** 2).mean())), rmse_log=float(torch.sqrt((d ** 2).mean())),
                silog=float(torch.sqrt(torch.clamp((d ** 2).mean() - d.mean() ** 2, min=0)) * 100),
                d1=float((ratio < 1.25).double().mean()), d2=float((ratio < 1.25 ** 2).double().mean()),
                d3=float((ratio < 1.25 ** 3).double().mean()), pixels=int(m.sum()))


@dataclass
class TrainConfig:
    iterations: int = 2000
    batch: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    width: int = 32
    seed: int = 0
    val_every: int = 500
    checkpoint_every: int = 500


def deterministic(seed: int) -> None:
    import os
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def predict(net: DepthUNet, voxels: torch.Tensor, device: torch.device, batch: int = 16) -> torch.Tensor:
    out = []
    for i in range(0, len(voxels), batch):
        out.append(net(voxels[i:i + batch].to(device).float())[:, 0].cpu())
    return torch.cat(out)


@torch.no_grad()
def evaluate_arrays(net: DepthUNet, voxels: torch.Tensor, depths: torch.Tensor, device: torch.device) -> Dict[str, Dict[str, float]]:
    """Pixel-pooled metrics over all samples with any target (absolute and median-scaled) + per-frame means."""
    keep = (depths > 0).flatten(1).any(1)
    P = predict(net, voxels[keep], device); G = depths[keep].float()
    per_frame = [depth_metrics(p, g) for p, g in zip(P, G)]
    return dict(absolute=depth_metrics(P, G), median_scaled=depth_metrics(P, G, median_scale=True),
                frame_mean={k: float(np.mean([f[k] for f in per_frame])) for k in per_frame[0]}, samples=int(keep.sum()))


def train_depth_resumable(train_vox: torch.Tensor, train_depth: torch.Tensor, val_vox: torch.Tensor, val_depth: torch.Tensor,
                          cfg: TrainConfig, device: torch.device, run_dir: Path, log=print) -> Dict:
    """Train with periodic checkpoints (model, optimiser, scheduler, RNG, history) and
    sim-domain validation; resumes from ``run_dir/last.pt``.  The checkpoint with the
    lowest validation SILog is kept as ``best.pt`` (selection never sees real test data)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    deterministic(cfg.seed)
    bins = train_vox.shape[1]
    net = DepthUNet(bins, cfg.width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.iterations, pct_start=0.1)
    usable = torch.nonzero((train_depth > 0).flatten(1).any(1)).flatten().tolist()
    rng = random.Random(cfg.seed)
    state = dict(it=0, history=[], val=[], best=None)
    last = run_dir / 'last.pt'
    if last.is_file():
        ck = torch.load(last, map_location='cpu', weights_only=False)
        if ck['config'] != vars(cfg):
            raise RuntimeError(f'{last}: checkpoint was written with a different TrainConfig')
        net.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler'])
        rng.setstate(ck['py_rng']); torch.set_rng_state(ck['torch_rng'])
        if torch.cuda.is_available() and ck.get('cuda_rng') is not None: torch.cuda.set_rng_state(ck['cuda_rng'])
        state = ck['state']; log(f'[sim2real-depth] resumed at it {state["it"]}')

    def save(path):
        tmp = path.with_suffix('.tmp')
        torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(), py_rng=rng.getstate(),
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                        state=state, config=vars(cfg)), tmp)
        tmp.replace(path)

    net.train()
    for it in range(state['it'] + 1, cfg.iterations + 1):
        idx = [usable[rng.randrange(len(usable))] for _ in range(cfg.batch)]
        v = train_vox[idx].float(); d = train_depth[idx].float()
        flip = torch.rand(len(idx)) < 0.5
        v[flip] = v[flip].flip(-1); d[flip] = d[flip].flip(-1)
        loss = silog_loss(net(v.to(device))[:, 0], d.to(device))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        state['history'].append(loss.item()); state['it'] = it
        if it == 1 or it % 250 == 0 or it == cfg.iterations:
            log(f'[sim2real-depth] it {it}/{cfg.iterations} silog {np.mean(state["history"][-250:]):.3f}')
        if it % cfg.val_every == 0 or it == cfg.iterations:
            net.eval(); m = evaluate_arrays(net, val_vox, val_depth, device); net.train()
            state['val'].append(dict(it=it, silog=m['absolute']['silog'], abs_rel=m['absolute']['abs_rel']))
            log(f'[sim2real-depth] val it {it}: silog {m["absolute"]["silog"]:.2f} absrel {m["absolute"]["abs_rel"]:.4f}')
            if state['best'] is None or m['absolute']['silog'] < state['best']['silog']:
                state['best'] = dict(it=it, silog=m['absolute']['silog']); save(run_dir / 'best.pt')
        if it % cfg.checkpoint_every == 0 or it == cfg.iterations:
            save(last)
    net.eval()
    return state


def load_net(path: Path, bins: int, width: int, device) -> DepthUNet:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    net = DepthUNet(bins, width).to(device); net.load_state_dict(ck['model']); net.eval()
    return net
