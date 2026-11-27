"""Dense-frame numerical oracle for event simulation (TEST / GATE ONLY).

Never import this module from the direct tangent pipeline path.
Oracle events come from high-rate RGB renders + log-luminance threshold
crossings with linear interpolation between adjacent frames.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from evroot.io.event_writer import EventWriter
from evroot.io.metadata import EventStreamMetadata
from evroot.renderer.reference_rasterizer import (
    LUMA,
    evaluate_sh_with_tangent,
    quat_to_rotmat,
)
from evroot.renderer.render_types import (
    CameraState,
    CameraTangent,
    GaussianPrimitives,
    GaussianTangents,
)
from evroot.sensor.event_state import EventBatch

# ---------------------------------------------------------------------------
# Oracle-only RGB compositor (shares geometry with reference, outputs RGB)
# ---------------------------------------------------------------------------


class OracleRGBCompositor:
    """Alpha-composite RGB (not used by direct tangent path)."""

    def __init__(self, tau_max: float = 0.999, bg_rgb: float = 0.0, tile_margin: float = 0.0):
        self.tau_max = tau_max
        self.bg = bg_rgb
        self.tile_margin = tile_margin

    def __call__(
        self,
        gaussians: GaussianPrimitives,
        camera: CameraState,
        tangents: Optional[GaussianTangents] = None,
        camera_tangent: Optional[CameraTangent] = None,
    ) -> Tensor:
        """Return RGB float tensor [H, W, 3] in [0, 1]."""
        device = gaussians.means3d.device
        dtype = gaussians.means3d.dtype
        H, W = camera.height, camera.width
        K = camera.intrinsics.to(device=device, dtype=dtype)
        w2c = camera.world_to_camera.to(device=device, dtype=dtype)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        means = gaussians.means3d
        means_dt = (
            tangents.means3d_dt
            if tangents is not None
            else torch.zeros_like(means)
        )
        R_g = quat_to_rotmat(gaussians.rotations)
        scales = gaussians.scales
        S = torch.diag_embed(scales * scales)
        cov_w = R_g @ S @ R_g.transpose(-1, -2)

        ones = torch.ones(means.shape[0], 1, device=device, dtype=dtype)
        means_h = torch.cat([means, ones], dim=-1)
        cam_h = (w2c @ means_h.unsqueeze(-1)).squeeze(-1)
        X, Y, Z = cam_h[:, 0], cam_h[:, 1], cam_h[:, 2]
        valid = Z > 1e-4
        u = fx * X / Z + cx
        v = fy * Y / Z + cy

        R_cw = w2c[:3, :3]
        cov_c = R_cw @ cov_w @ R_cw.transpose(-1, -2)
        J = torch.zeros(means.shape[0], 2, 3, device=device, dtype=dtype)
        J[:, 0, 0] = fx / Z
        J[:, 0, 2] = -fx * X / (Z * Z)
        J[:, 1, 1] = fy / Z
        J[:, 1, 2] = -fy * Y / (Z * Z)
        cov2 = J @ cov_c @ J.transpose(-1, -2)
        eye2 = torch.eye(2, device=device, dtype=dtype).expand(cov2.shape[0], 2, 2)
        cov2 = cov2 + eye2 * 0.3
        det = cov2[:, 0, 0] * cov2[:, 1, 1] - cov2[:, 0, 1] * cov2[:, 1, 0]
        inv_det = 1.0 / det.clamp_min(1e-12)
        Q = torch.zeros_like(cov2)
        Q[:, 0, 0] = cov2[:, 1, 1] * inv_det
        Q[:, 1, 1] = cov2[:, 0, 0] * inv_det
        Q[:, 0, 1] = Q[:, 1, 0] = -cov2[:, 0, 1] * inv_det

        cam_center = torch.linalg.inv(w2c)[:3, 3]
        dirs = means - cam_center
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sh_dt = (
            tangents.sh_coeffs_dt
            if tangents is not None
            else torch.zeros_like(gaussians.sh_coeffs)
        )
        dirs_dt = torch.zeros_like(dirs)
        rgb, _ = evaluate_sh_with_tangent(gaussians.sh_coeffs, sh_dt, dirs, dirs_dt)

        opac = gaussians.opacity.squeeze(-1)
        order = torch.argsort(Z)
        RGB = torch.zeros(H, W, 3, device=device, dtype=dtype)
        Tmap = torch.ones(H, W, device=device, dtype=dtype)

        ys = torch.arange(H, device=device, dtype=dtype)
        xs = torch.arange(W, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        for idx in order.tolist():
            if not bool(valid[idx]):
                continue
            ui, vi = u[idx], v[idx]
            if self.tile_margin <= 0:
                x0, x1, y0, y1 = 0, W, 0, H
            else:
                eig = torch.linalg.eigvalsh(cov2[idx])
                rad = float(self.tile_margin * torch.sqrt(eig.max().clamp_min(1e-6)))
                x0 = max(0, int(ui - rad))
                x1 = min(W, int(ui + rad) + 1)
                y0 = max(0, int(vi - rad))
                y1 = min(H, int(vi + rad) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            px = grid_x[y0:y1, x0:x1]
            py = grid_y[y0:y1, x0:x1]
            dx = torch.stack([px - ui, py - vi], dim=-1)
            Qi = Q[idx]
            Qd = torch.einsum("ij,...j->...i", Qi, dx)
            p = -0.5 * (dx * Qd).sum(-1)
            g = torch.exp(p.clamp(min=-50.0))
            tau = (opac[idx] * g).clamp(0.0, self.tau_max)
            T_patch = Tmap[y0:y1, x0:x1]
            w = T_patch * tau
            RGB[y0:y1, x0:x1] = RGB[y0:y1, x0:x1] + w.unsqueeze(-1) * rgb[idx]
            Tmap[y0:y1, x0:x1] = T_patch * (1.0 - tau)

        RGB = RGB + Tmap.unsqueeze(-1) * self.bg
        return RGB.clamp(0.0, 1.0)


# Alias kept for docs / older imports (OracleRGBRasterizer name in gate MD).
OracleRGBRasterizer = OracleRGBCompositor


def rgb_to_log_luminance(rgb: Tensor, eps: float = 1e-6) -> Tensor:
    """Match ReferenceTangentRasterizer: L = log(Y + eps), not clamp-floor."""
    luma = LUMA.to(device=rgb.device, dtype=rgb.dtype)
    y = (rgb * luma).sum(-1)
    from evroot.sensor.radiometry import apply
    return apply(torch.log(y + eps), eps=eps)[0]


def events_from_log_sequence(
    L_seq: Tensor,
    times: Sequence[float],
    *,
    contrast_positive: float = 0.2,
    contrast_negative: float = 0.2,
    max_events_per_pixel: int = 4096,
    initial_reference: Optional[Tensor] = None,
) -> EventBatch:
    """Generate events via linear interp of L between adjacent dense frames.

    Multi-event threshold crossings within a frame interval are emitted.
    """
    if L_seq.ndim != 3 or L_seq.shape[0] < 2:
        raise ValueError('Dense event generation requires at least two [H,W] signals')
    T, H, W = L_seq.shape
    if len(times)!=T or not np.isfinite(times).all() or not (np.diff(times)>0).all():
        raise ValueError('Dense signal timestamps must be finite and strictly increasing')
    if not bool(torch.isfinite(L_seq).all()):
        raise ValueError('Dense signals must be finite')
    device = L_seq.device
    # Threshold state is recurrent. FP32 accumulation drifts even when each
    # rendered signal is valid FP32; use the same FP64 threshold state as the
    # direct and fixed-step solvers. Promote only two frames at a time.
    L_ref = L_seq[0].to(torch.float64).clone()
    xs_all: List[Tensor] = []
    ys_all: List[Tensor] = []
    ts_all: List[Tensor] = []
    ps_all: List[Tensor] = []
    Cp, Cn = float(contrast_positive), float(contrast_negative)
    if min(Cp,Cn)<=0 or not math.isfinite(Cp+Cn) or max_events_per_pixel<1:
        raise ValueError('Positive finite contrast and event capacity required')
    if initial_reference is not None:
        if initial_reference.shape!=(H,W) or not bool(torch.isfinite(initial_reference).all()):
            raise ValueError('Initial reference must be finite and match the sensor shape')
        L_ref=initial_reference.to(device=device,dtype=torch.float64).clone()
        residual=L_seq[0].double()-L_ref
        if bool(((residual<=-Cn)|(residual>=Cp)).any()):
            raise ValueError('Initial reference must lie strictly inside its contrast thresholds')
    safety = int(max_events_per_pixel)+1  # Extra pass proves that emission finished.

    for i in range(T - 1):
        t0 = float(times[i])
        t1 = float(times[i + 1])
        dt = t1 - t0
        if dt <= 0:
            continue
        L0 = L_seq[i].to(torch.float64)
        L1 = L_seq[i + 1].to(torch.float64)
        # Remaining work along the segment; iterate multi-crossings.
        # Parametrize L(a) = L0 + a*(L1-L0), a in [0,1], time = t0 + a*dt.
        # After each event at alpha*, update L_ref and continue from that alpha.
        alpha_cursor = torch.zeros(H, W, device=device, dtype=L0.dtype)
        for _ in range(safety):
            dL = L1 - L0
            # Solve L0 + a*(L1-L0) = L_ref + Cp  (or -Cn)
            # a = (L_ref + C - L0) / (L1 - L0)
            denom = dL.clone()
            # avoid div0; treat flat as no event
            pos_num = L_ref + Cp - L0
            neg_num = L_ref - Cn - L0
            a_pos = pos_num / denom
            a_neg = neg_num / denom
            # Valid: denom != 0, a in (alpha_cursor, 1]
            eps_a = 1e-12
            valid_pos = (
                (denom > eps_a)
                & (a_pos > alpha_cursor + 1e-15)
                & (a_pos <= 1.0 + 1e-12)
                & torch.isfinite(a_pos)
            )
            valid_neg = (
                (denom < -eps_a)
                & (a_neg > alpha_cursor + 1e-15)
                & (a_neg <= 1.0 + 1e-12)
                & torch.isfinite(a_neg)
            )
            # Also allow crossing when denom has correct sign for remaining threshold
            # (already encoded). If both, take earliest a.
            both = valid_pos & valid_neg
            take_pos = valid_pos & (~both | (a_pos <= a_neg))
            take_neg = valid_neg & (~both | (a_neg < a_pos))
            if not (bool(take_pos.any()) or bool(take_neg.any())):
                break
            if _==max_events_per_pixel:
                raise RuntimeError('Dense event generation exceeded per-pixel event capacity')
            # Pick global earliest event among candidates: process all earliest
            # alphas that share the min in one sweep per polarity groups carefully.
            # Vectorized: take min alpha among candidates, emit all at that alpha
            # (pixels may differ). Safer loop: emit each pixel's next event.
            a_next = torch.full((H, W), float("inf"), device=device, dtype=L0.dtype)
            a_next = torch.where(take_pos, a_pos, a_next)
            a_next = torch.where(take_neg, torch.minimum(a_next, a_neg), a_next)
            finite = torch.isfinite(a_next)
            if not bool(finite.any()):
                break
            # Emit all pixels whose next event is within this pass:
            # use each pixel's own next alpha (standard DVS dense-frame method).
            emit_pos = take_pos
            emit_neg = take_neg
            if emit_pos.any():
                ys, xs = torch.where(emit_pos)
                aa = a_pos[ys, xs].clamp(0, 1)
                ts = t0 + aa.to(torch.float64) * dt
                xs_all.append(xs.to(torch.int32))
                ys_all.append(ys.to(torch.int32))
                ts_all.append(ts)
                ps_all.append(torch.ones(ys.numel(), dtype=torch.int8, device=device))
                L_ref = L_ref.clone()
                L_ref[ys, xs] = L_ref[ys, xs] + Cp
                alpha_cursor = alpha_cursor.clone()
                alpha_cursor[ys, xs] = aa

            if emit_neg.any():
                ys, xs = torch.where(emit_neg)
                aa = a_neg[ys, xs].clamp(0, 1)
                ts = t0 + aa.to(torch.float64) * dt
                xs_all.append(xs.to(torch.int32))
                ys_all.append(ys.to(torch.int32))
                ts_all.append(ts)
                ps_all.append(-torch.ones(ys.numel(), dtype=torch.int8, device=device))
                L_ref = L_ref.clone()
                L_ref[ys, xs] = L_ref[ys, xs] - Cn
                alpha_cursor = alpha_cursor.clone()
                alpha_cursor[ys, xs] = aa

        else:
            raise RuntimeError('Dense event generation did not finish within its explicit event capacity')

    if not xs_all:
        return EventBatch(
            x=torch.empty(0, dtype=torch.int32, device=device),
            y=torch.empty(0, dtype=torch.int32, device=device),
            t=torch.empty(0, dtype=torch.float64, device=device),
            p=torch.empty(0, dtype=torch.int8, device=device),
        )
    from evroot.sensor.event_state import sort_events_stable

    return sort_events_stable(
        EventBatch(
            x=torch.cat(xs_all),
            y=torch.cat(ys_all),
            t=torch.cat(ts_all),
            p=torch.cat(ps_all),
        )
    )


@dataclass
class DenseOracleResult:
    events: EventBatch
    dt_ref: float
    times: List[float]
    n_frames: int
    output_h5: Optional[Path] = None
    convergence: Optional[Dict[str, Any]] = None


def render_log_sequence(
    scene,
    times: Sequence[float],
    *,
    luminance_epsilon: float = 1e-6,
) -> Tensor:
    """Render oracle RGB→log-L at each timestamp. Shape [T,H,W]."""
    comp = OracleRGBCompositor()
    frames = []
    for t in times:
        gaussians, tangents, camera, cam_tang = scene.sample_with_tangent(float(t))
        rgb = comp(gaussians, camera, tangents=tangents, camera_tangent=cam_tang)
        frames.append(rgb_to_log_luminance(rgb, eps=luminance_epsilon))
    return torch.stack(frames, dim=0)


def generate_dense_oracle_events(
    scene,
    *,
    start_time: float,
    end_time: float,
    dt_ref: float,
    contrast_positive: float = 0.2,
    contrast_negative: float = 0.2,
    luminance_epsilon: float = 1e-6,
    output_h5: Optional[str | Path] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> DenseOracleResult:
    n = int(math.floor((end_time - start_time) / dt_ref)) + 1
    times = [start_time + i * dt_ref for i in range(n)]
    if times[-1] < end_time - 1e-15:
        times.append(end_time)
    L_seq = render_log_sequence(scene, times, luminance_epsilon=luminance_epsilon)
    events = events_from_log_sequence(
        L_seq,
        times,
        contrast_positive=contrast_positive,
        contrast_negative=contrast_negative,
    )
    out_path = None
    if output_h5 is not None:
        out_path = Path(output_h5)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        H = int(height if height is not None else L_seq.shape[1])
        W = int(width if width is not None else L_seq.shape[2])
        meta = EventStreamMetadata(
            width=W,
            height=H,
            start_time=start_time,
            end_time=end_time,
            method="dense_frame_oracle",
            scene_name="oracle",
            checkpoint="synthetic",
            contrast_positive=contrast_positive,
            contrast_negative=contrast_negative,
            config_hash="",
            git_commit="",
        )
        with EventWriter(out_path, meta, compression="gzip") as writer:
            writer.append(events)
    return DenseOracleResult(
        events=events,
        dt_ref=dt_ref,
        times=times,
        n_frames=len(times),
        output_h5=out_path,
    )


def choose_converged_dt_ref(
    scene,
    *,
    start_time: float,
    end_time: float,
    contrast_positive: float = 0.2,
    contrast_negative: float = 0.2,
    luminance_epsilon: float = 1e-6,
    candidates: Sequence[float] = (62.5e-6, 31.25e-6, 15.625e-6),
    max_halves: int = 3,
) -> Tuple[float, Dict[str, Any]]:
    """Pick finest dt_ref meeting relative count / F1 / timestamp criteria vs previous."""
    from evroot.evaluation.event_matching import default_time_tolerance, match_events

    dts = list(candidates)
    results = []
    prev = None
    accepted = None
    for k in range(len(dts) + max_halves):
        if k < len(dts):
            dt = dts[k]
        else:
            dt = dts[-1] / (2 ** (k - len(dts) + 1))
            dts.append(dt)
        cur = generate_dense_oracle_events(
            scene,
            start_time=start_time,
            end_time=end_time,
            dt_ref=dt,
            contrast_positive=contrast_positive,
            contrast_negative=contrast_negative,
            luminance_epsilon=luminance_epsilon,
        )
        entry: Dict[str, Any] = {
            "dt_ref": dt,
            "n_events": len(cur.events),
            "n_frames": cur.n_frames,
        }
        if prev is not None:
            tol = default_time_tolerance(dt)
            m = match_events(cur.events, prev.events, time_tolerance=tol)
            # Compare finer (cur) vs coarser (prev): relative count diff uses prev as baseline
            rel = abs(len(cur.events) - len(prev.events)) / max(len(prev.events), 1)
            entry["vs_coarser"] = {
                "relative_count_diff": rel,
                "f1": m["f1"],
                "timestamp_median": m["timestamp_median"],
                "time_tolerance": tol,
            }
            ok = (
                rel < 0.002
                and m["f1"] > 0.995
                and (
                    (not np.isfinite(m["timestamp_median"]))
                    or m["timestamp_median"] < 2.0 * dt
                )
            )
            entry["converged_vs_coarser"] = bool(ok)
            if ok:
                accepted = dt
                results.append(entry)
                break
        results.append(entry)
        prev = cur

    if accepted is None:
        accepted = dts[-1]
    return float(accepted), {"candidates": results, "accepted_dt_ref": accepted}
