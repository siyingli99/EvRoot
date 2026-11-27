"""Gsplat-aligned projection + luminance tangent compositing.

Matches stock gsplat 1.3.0 classic rasterize conventions used by
``GsplatPrimalBackend`` so analytic L agrees with gsplat RGB→logL:

- perspective J uses FOV-clamped tx/ty (gsplat ``_persp_proj``)
- 2D cov += eps2d * I; conics / Q as inverse covariance
- splat support = ceil(3 * sqrt(max eig of cov2d)) (not full-frame)
- pixel centers at (x+0.5, y+0.5)
- alpha = min(0.999, opac * exp(-sigma)); skip alpha < 1/255
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

from evroot.renderer.reference_rasterizer import (
    LUMA,
    evaluate_sh_with_tangent,
    quat_to_rotmat,
    quat_to_rotmat_with_tangent,
)
from evroot.renderer.render_types import (
    CameraState,
    CameraTangent,
    GaussianPrimitives,
    GaussianTangents,
    TangentRenderOutput,
)

ALPHA_EPS = 1.0 / 255.0
GSPLAT_TILE_SIZE = 16


def _small_matmul(a, b):
    """Fixed-size broadcast matrix products as fusible pointwise expressions.

    General batched GEMM launches are expensive for millions of 2x2/3x3
    products. Keep the same algebra; torch.compile can fuse these expressions
    with projection and its JVP. The ordinary matmul path remains a reference.
    """
    rows=[]
    for i in range(a.shape[-2]):
        row=[]
        for j in range(b.shape[-1]):
            value=a[...,i,0]*b[...,0,j]
            for k in range(1,a.shape[-1]):
                value=value+a[...,i,k]*b[...,k,j]
            row.append(value)
        rows.append(torch.stack(row,dim=-1))
    return torch.stack(rows,dim=-2)


def stable_depth_order(primitives, camera, device, *, sort=True):
    """Compute ordering in pose precision before FP32 projection rounds depths.

    A false swap between nearly coincident splats can create a large radiance
    jump even when their projected means and covariances change smoothly.
    This does not smooth actual depth crossings; those remain visibility events.
    """
    import os
    asynchronous=os.environ.get('EVENTGS_ASYNC_TRANSFERS','0')=='1'
    means=primitives.means3d.to(device=device,dtype=torch.float64,non_blocking=asynchronous)
    row=camera.world_to_camera[2].to(device=device,dtype=torch.float64,non_blocking=asynchronous)
    depth=(means*row[:3]).sum(-1)+row[3]
    return depth,torch.argsort(depth,stable=True) if sort else None


def active_depth_order(proj,depth,height,width):
    """Sort only splats whose EXACT projected parent rectangle is nonempty.

    Global primitive identity stays unchanged. Stable sorting preserves the
    original tie convention, including coincident depths. This omits only
    splats which the existing raster tile index would never visit.
    """
    from evroot.renderer.tile_index import tile_bounds
    identity=torch.arange(len(depth),device=depth.device)
    bounds=tile_bounds({**proj,'order':identity},height,width,16)
    active=torch.where((bounds[:,2]>bounds[:,0])&(bounds[:,3]>bounds[:,1]))[0]
    return active[torch.argsort(depth[active],stable=True)]


def _gsplat_tile_pixel_bounds(
    ui: float,
    vi: float,
    radius: float,
    *,
    H: int,
    W: int,
    tile_size: int = GSPLAT_TILE_SIZE,
) -> Tuple[int, int, int, int]:
    """Return gsplat's tile-expanded pixel candidate rectangle.

    ``isect_tiles.cu`` first maps the projected radius to intersecting tiles;
    rasterization then evaluates every pixel in those tiles.  Clipping directly
    to ``mean +/- radius`` drops valid alpha tails near a tile boundary.
    """
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    tile_w = (int(W) + tile_size - 1) // tile_size
    tile_h = (int(H) + tile_size - 1) // tile_size
    tx0 = max(0, min(tile_w, math.floor((float(ui) - float(radius)) / tile_size)))
    tx1 = max(0, min(tile_w, math.ceil((float(ui) + float(radius)) / tile_size)))
    ty0 = max(0, min(tile_h, math.floor((float(vi) - float(radius)) / tile_size)))
    ty1 = max(0, min(tile_h, math.ceil((float(vi) + float(radius)) / tile_size)))
    return (
        tx0 * tile_size,
        min(int(W), tx1 * tile_size),
        ty0 * tile_size,
        min(int(H), ty1 * tile_size),
    )


def project_with_tangents_gsplat_style(
    gaussians: GaussianPrimitives,
    tangents: GaussianTangents,
    camera: CameraState,
    camera_tangent: CameraTangent,
    *,
    near_plane: float,
    far_plane: float = 1e10,
    eps2d: float = 0.3,
    support_alpha_epsilon: float | None = None,
    elementwise_projection: bool = False,
    sort_depth: bool = True,
) -> Dict[str, Tensor]:
    """Analytic 3D→2D projection matching gsplat ``fully_fused_projection`` math."""
    device = gaussians.means3d.device
    def mm(a,b):
        return _small_matmul(a,b) if elementwise_projection else a@b
    dtype = gaussians.means3d.dtype
    H, W = int(camera.height), int(camera.width)
    K = camera.intrinsics.to(device=device, dtype=dtype)
    w2c = camera.world_to_camera.to(device=device, dtype=dtype)
    dw2c = camera_tangent.d_world_to_camera_dt.to(device=device, dtype=dtype)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    projection_width,projection_height,origin_x,origin_y=camera.projection_window or (W,H,0,0)
    cx_native,cy_native=cx+origin_x,cy+origin_y

    means = gaussians.means3d
    means_dt = tangents.means3d_dt
    R_g, dR = quat_to_rotmat_with_tangent(gaussians.rotations, tangents.rotations_dt)
    scales = gaussians.scales
    S = torch.diag_embed(scales * scales)
    cov_w = mm(mm(R_g,S),R_g.transpose(-1,-2))
    cov_w_dt = mm(mm(dR,S),R_g.transpose(-1,-2)) + mm(mm(R_g,S),dR.transpose(-1,-2))
    scales_dt = tangents.scales_dt
    dS = torch.diag_embed(2.0 * scales * scales_dt)
    cov_w_dt = cov_w_dt + mm(mm(R_g,dS),R_g.transpose(-1,-2))

    ones = torch.ones(means.shape[0], 1, device=device, dtype=dtype)
    means_h = torch.cat([means, ones], dim=-1)
    means_h_dt = torch.cat([means_dt, torch.zeros_like(ones)], dim=-1)
    cam_h = mm(w2c,means_h.unsqueeze(-1)).squeeze(-1)
    cam_h_dt = (mm(dw2c,means_h.unsqueeze(-1))+mm(w2c,means_h_dt.unsqueeze(-1))).squeeze(-1)
    X, Y, Z = cam_h[:, 0], cam_h[:, 1], cam_h[:, 2]
    Xd, Yd, Zd = cam_h_dt[:, 0], cam_h_dt[:, 1], cam_h_dt[:, 2]

    # means2d from unclamped camera means (gsplat)
    # Cropping selects native rays; it must not narrow the covariance FOV
    # clamp or change the rounding of a native projected pixel center.
    u = (fx * X / Z + cx_native)-origin_x
    v = (fy * Y / Z + cy_native)-origin_y
    u_dt = fx * (Xd * Z - X * Zd) / (Z * Z)
    v_dt = fy * (Yd * Z - Y * Zd) / (Z * Z)

    # FOV clamp for Jacobian only (gsplat _persp_proj)
    tan_fovx = 0.5 * projection_width / fx
    tan_fovy = 0.5 * projection_height / fy
    lim_x_pos = (projection_width - cx_native) / fx + 0.3 * tan_fovx
    lim_x_neg = cx_native / fx + 0.3 * tan_fovx
    lim_y_pos = (projection_height - cy_native) / fy + 0.3 * tan_fovy
    lim_y_neg = cy_native / fy + 0.3 * tan_fovy
    xz = X / Z
    yz = Y / Z
    xz_c = xz.clamp(-lim_x_neg, lim_x_pos)
    yz_c = yz.clamp(-lim_y_neg, lim_y_pos)
    # Inside FOV lim → pass through xz_dt; at clamp boundary derivative is 0
    inside_x = (xz > -lim_x_neg) & (xz < lim_x_pos)
    inside_y = (yz > -lim_y_neg) & (yz < lim_y_pos)
    xz_dt = (Xd * Z - X * Zd) / (Z * Z)
    yz_dt = (Yd * Z - Y * Zd) / (Z * Z)
    xz_c_dt = torch.where(inside_x, xz_dt, torch.zeros_like(xz_dt))
    yz_c_dt = torch.where(inside_y, yz_dt, torch.zeros_like(yz_dt))
    tx = Z * xz_c
    ty = Z * yz_c
    tx_dt = Zd * xz_c + Z * xz_c_dt
    ty_dt = Zd * yz_c + Z * yz_c_dt
    tz = Z
    tz2 = Z * Z
    tz_dt = Zd

    R_cw = w2c[:3, :3]
    dR_cw = dw2c[:3, :3]
    cov_c = mm(mm(R_cw,cov_w),R_cw.transpose(-1,-2))
    cov_c_dt = (
        mm(mm(dR_cw,cov_w),R_cw.transpose(-1,-2))
        + mm(mm(R_cw,cov_w_dt),R_cw.transpose(-1,-2))
        + mm(mm(R_cw,cov_w),dR_cw.transpose(-1,-2))
    )

    J = torch.zeros(means.shape[0], 2, 3, device=device, dtype=dtype)
    J[:, 0, 0] = fx / tz
    J[:, 0, 2] = -fx * tx / tz2
    J[:, 1, 1] = fy / tz
    J[:, 1, 2] = -fy * ty / tz2
    J_dt = torch.zeros_like(J)
    J_dt[:, 0, 0] = -fx * tz_dt / tz2
    J_dt[:, 0, 2] = -fx * (tx_dt * tz2 - tx * 2 * tz * tz_dt) / (tz2 * tz2)
    J_dt[:, 1, 1] = -fy * tz_dt / tz2
    J_dt[:, 1, 2] = -fy * (ty_dt * tz2 - ty * 2 * tz * tz_dt) / (tz2 * tz2)

    cov2 = mm(mm(J,cov_c),J.transpose(-1,-2))
    cov2_dt = (
        mm(mm(J_dt,cov_c),J.transpose(-1,-2))
        + mm(mm(J,cov_c_dt),J.transpose(-1,-2))
        + mm(mm(J,cov_c),J_dt.transpose(-1,-2))
    )
    eye2 = torch.eye(2, device=device, dtype=dtype).expand(cov2.shape[0], 2, 2)
    cov2 = cov2 + eye2 * eps2d
    det = cov2[:, 0, 0] * cov2[:, 1, 1] - cov2[:, 0, 1] * cov2[:, 1, 0]
    det = det.clamp_min(1e-10)
    inv_det = 1.0 / det
    Q = torch.zeros_like(cov2)
    Q[:, 0, 0] = cov2[:, 1, 1] * inv_det
    Q[:, 1, 1] = cov2[:, 0, 0] * inv_det
    Q[:, 0, 1] = Q[:, 1, 0] = -cov2[:, 0, 1] * inv_det
    Q_dt = mm(mm(-Q,cov2_dt),Q)

    # gsplat radius: ceil(3 * sqrt(max eigenvalue of cov2))
    b = 0.5 * (cov2[:, 0, 0] + cov2[:, 1, 1])
    v1 = b + torch.sqrt((b * b - det).clamp_min(0.01))
    radius_factor = 3.0 if support_alpha_epsilon is None else math.sqrt(-2*math.log(support_alpha_epsilon))
    radius = torch.ceil(radius_factor * torch.sqrt(v1))
    valid = (det > 0) & (Z > near_plane) & (Z < far_plane)
    radius = torch.where(valid, radius, torch.zeros_like(radius))
    inside = (
        (u + radius > 0)
        & (u - radius < W)
        & (v + radius > 0)
        & (v - radius < H)
    )
    radius = torch.where(inside, radius, torch.zeros_like(radius))
    valid = valid & (radius > 0)

    c2w = torch.linalg.inv(w2c)
    dc2w = mm(mm(-c2w,dw2c),c2w)
    cam_center = c2w[:3, 3]
    cam_center_dt = dc2w[:3, 3]
    dirs = means - cam_center
    dir_norm = dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    dirs = dirs / dir_norm
    v_dot = means_dt - cam_center_dt
    # d/dt (v/||v||) = (I - dd^T) v_dot / ||v||
    dirs_dt = (v_dot - dirs * (dirs * v_dot).sum(-1, keepdim=True)) / dir_norm
    rgb, rgb_dt = evaluate_sh_with_tangent(
        gaussians.sh_coeffs, tangents.sh_coeffs_dt, dirs, dirs_dt,
        elementwise_reduction=elementwise_projection,
    )
    # Keep the coefficients as scalar constants inside the compiled graph.
    # Passing the module-level CPU tensor through ``torch.compile`` prevents
    # CUDA-graph capture and adds a tiny host-to-device copy to every query.
    y_g = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    y_g_dt = (
        0.299 * rgb_dt[:, 0] + 0.587 * rgb_dt[:, 1] + 0.114 * rgb_dt[:, 2]
    )
    opac = gaussians.opacity.squeeze(-1)
    opac_dt = tangents.opacity_dt.squeeze(-1)
    # Front-to-back: near first (ascending depth), matching gsplat tile depth sort
    order = torch.argsort(Z) if sort_depth else torch.arange(Z.numel(),device=device)
    return {
        "u": u,
        "v": v,
        "u_dt": u_dt,
        "v_dt": v_dt,
        "Q": Q,
        "Q_dt": Q_dt,
        "y": y_g,
        "y_dt": y_g_dt,
        # Pre-composite RGB (same SH as y) so the oracle compositor can share weights.
        "rgb": rgb,
        "opac": opac,
        "opac_dt": opac_dt,
        "valid": valid,
        "order": order,
        "Z": Z,
        "radius": radius,
    }


def composite_luminance_tangent_torch(
    proj: Dict[str, Tensor],
    *,
    H: int,
    W: int,
    eps: float,
    tau_max: float = 0.999,
    bg: float = 0.0,
    alpha_eps: float = ALPHA_EPS,
    tile_size: int = GSPLAT_TILE_SIZE,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> TangentRenderOutput:
    """Front-to-back luminance composite with gsplat alpha / pixel-center rules.

    ``roi`` is an ``(x0, y0, x1, y1)`` crop in full-sensor coordinates.  The
    projection and gsplat tile candidates still use the full ``H``/``W``;
    only pixels inside the crop are composited and returned.
    """
    device = proj["u"].device
    dtype = proj["u"].dtype
    if roi is None:
        rx0, ry0, rx1, ry1 = 0, 0, int(W), int(H)
    else:
        rx0, ry0, rx1, ry1 = (int(v) for v in roi)
        if not (0 <= rx0 < rx1 <= int(W) and 0 <= ry0 < ry1 <= int(H)):
            raise ValueError(f"invalid roi={roi} for image {W}x{H}")

    # Eliminate invalid and off-ROI Gaussians in one device operation before
    # the scalar front-to-back loop.  The previous per-Gaussian bool/float
    # checks synchronized CUDA even for thousands of irrelevant primitives.
    candidate = proj["valid"] & (proj["radius"] > 0)
    if roi is not None:
        tile_w = (int(W) + tile_size - 1) // tile_size
        tile_h = (int(H) + tile_size - 1) // tile_size
        tx0 = torch.floor((proj["u"] - proj["radius"]) / tile_size).clamp(0, tile_w)
        tx1 = torch.ceil((proj["u"] + proj["radius"]) / tile_size).clamp(0, tile_w)
        ty0 = torch.floor((proj["v"] - proj["radius"]) / tile_size).clamp(0, tile_h)
        ty1 = torch.ceil((proj["v"] + proj["radius"]) / tile_size).clamp(0, tile_h)
        candidate = candidate & (
            (tx0 * tile_size < rx1)
            & (tx1 * tile_size > rx0)
            & (ty0 * tile_size < ry1)
            & (ty1 * tile_size > ry0)
        )
    order = proj["order"]
    order = order[candidate[order]]
    u = proj["u"][order]
    v = proj["v"][order]
    u_dt = proj["u_dt"][order]
    v_dt = proj["v_dt"][order]
    Q = proj["Q"][order]
    Q_dt = proj["Q_dt"][order]
    y = proj["y"][order]
    y_dt = proj["y_dt"][order]
    opac = proj["opac"][order]
    opac_dt = proj["opac_dt"][order]
    radius = proj["radius"][order]
    out_h, out_w = ry1 - ry0, rx1 - rx0

    # gsplat pixel centers in full-sensor coordinates
    ys = torch.arange(ry0, ry1, device=device, dtype=dtype) + 0.5
    xs = torch.arange(rx0, rx1, device=device, dtype=dtype) + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    Y_acc = torch.zeros(out_h, out_w, device=device, dtype=dtype)
    Y_dt_acc = torch.zeros(out_h, out_w, device=device, dtype=dtype)
    Tmap = torch.ones(out_h, out_w, device=device, dtype=dtype)
    T_dt = torch.zeros(out_h, out_w, device=device, dtype=dtype)
    alpha_acc = torch.zeros(out_h, out_w, device=device, dtype=dtype)
    dalpha_acc = torch.zeros(out_h, out_w, device=device, dtype=dtype)
    contrib = torch.zeros(out_h, out_w, device=device, dtype=torch.int32)
    stopped = torch.zeros(out_h, out_w, device=device, dtype=torch.bool)

    N = int(u.shape[0])
    for i in range(N):
        rad = float(radius[i])
        ui = float(u[i])
        vi = float(v[i])
        x0, x1, y0, y1 = _gsplat_tile_pixel_bounds(
            ui, vi, rad, H=H, W=W, tile_size=tile_size
        )
        ix0, ix1 = max(x0, rx0), min(x1, rx1)
        iy0, iy1 = max(y0, ry0), min(y1, ry1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        lx0, lx1 = ix0 - rx0, ix1 - rx0
        ly0, ly1 = iy0 - ry0, iy1 - ry0
        # Tile membership only selects candidates. Native rasterization decides
        # actual support with sigma / alpha skip / transmittance stop.
        px = grid_x[ly0:ly1, lx0:lx1]
        py = grid_y[ly0:ly1, lx0:lx1]
        dx = px - u[i]
        dy = py - v[i]
        a, b, c = Q[i, 0, 0], Q[i, 0, 1], Q[i, 1, 1]
        adt, bdt, cdt = Q_dt[i, 0, 0], Q_dt[i, 0, 1], Q_dt[i, 1, 1]
        Qd0 = a * dx + b * dy
        Qd1 = b * dx + c * dy
        p = -0.5 * (dx * Qd0 + dy * Qd1)
        dx_dt = -u_dt[i]
        dy_dt = -v_dt[i]
        Qdot_d0 = adt * dx + bdt * dy
        Qdot_d1 = bdt * dx + cdt * dy
        p_dt = -0.5 * (dx * Qdot_d0 + dy * Qdot_d1 + 2.0 * (dx_dt * Qd0 + dy_dt * Qd1))
        g = torch.exp(p.clamp(min=-50.0))
        g_dt = g * p_dt
        tau = (opac[i] * g).clamp(0.0, tau_max)
        alive = ~stopped[ly0:ly1, lx0:lx1]
        # gsplat: skip alpha < 1/255 (no transmittance update).
        active = alive & (tau >= alpha_eps)
        if not bool(active.any()):
            continue
        sat = tau >= tau_max - 1e-12
        tau_dt = opac_dt[i] * g + opac[i] * g_dt
        tau_dt = torch.where(sat, torch.zeros_like(tau_dt), tau_dt)

        T_patch = Tmap[ly0:ly1, lx0:lx1].clone()
        T_dt_patch = T_dt[ly0:ly1, lx0:lx1].clone()
        # next_T <= 1e-4: stop and do NOT accumulate the gaussian that triggers exit.
        next_T = T_patch * (1.0 - tau)
        will_stop = active & (next_T <= 1e-4)
        use = active & ~will_stop
        tau_dt = torch.where(use, tau_dt, torch.zeros_like(tau_dt))
        tau_use = torch.where(use, tau, torch.zeros_like(tau))
        w = T_patch * tau_use
        w_dt = T_dt_patch * tau_use + T_patch * tau_dt
        Y_acc[ly0:ly1, lx0:lx1] = Y_acc[ly0:ly1, lx0:lx1] + w * y[i]
        Y_dt_acc[ly0:ly1, lx0:lx1] = Y_dt_acc[ly0:ly1, lx0:lx1] + w_dt * y[i] + w * y_dt[i]
        alpha_acc[ly0:ly1, lx0:lx1] = alpha_acc[ly0:ly1, lx0:lx1] + w
        dalpha_acc[ly0:ly1, lx0:lx1] = dalpha_acc[ly0:ly1, lx0:lx1] + w_dt
        contrib[ly0:ly1, lx0:lx1] = contrib[ly0:ly1, lx0:lx1] + (w > 1e-8).to(torch.int32)
        Tmap[ly0:ly1, lx0:lx1] = torch.where(use, T_patch * (1.0 - tau_use), T_patch)
        T_dt[ly0:ly1, lx0:lx1] = torch.where(
            use, T_dt_patch * (1.0 - tau_use) - T_patch * tau_dt, T_dt_patch
        )
        stopped[ly0:ly1, lx0:lx1] = stopped[ly0:ly1, lx0:lx1] | will_stop

    Y = Y_acc + Tmap * bg
    Y_dt = Y_dt_acc + T_dt * bg
    L = torch.log(Y + eps)
    L_dt = Y_dt / (Y + eps)
    return TangentRenderOutput(
        log_luminance=L,
        dlog_luminance_dt=L_dt,
        alpha=alpha_acc.clamp(0, 1),
        dalpha_dt=dalpha_acc,
        contributor_count=contrib,
        luminance=Y,
        dluminance_dt=Y_dt,
    )


def overlay_gsplat_projection_meta(
    proj: Dict[str, Tensor],
    gaussians: GaussianPrimitives,
    camera: CameraState,
    *,
    near_plane: float,
    far_plane: float = 1e10,
    eps2d: float = 0.3,
) -> Dict[str, Tensor]:
    """Replace primal means2d/conics/radii/opac with stock gsplat CUDA projection.

    Tangents (u_dt, v_dt, Q_dt, …) stay from the analytic gsplat-style path.
    Requires CUDA + gsplat; raises on failure (no silent fallback).
    """
    if not torch.cuda.is_available():
        raise RuntimeError("overlay_gsplat_projection_meta requires CUDA")
    from gsplat.cuda._wrapper import fully_fused_projection

    device = torch.device("cuda")
    means = gaussians.means3d.to(device=device, dtype=torch.float32)
    quats = gaussians.rotations.to(device=device, dtype=torch.float32)
    scales = gaussians.scales.to(device=device, dtype=torch.float32)
    opac = gaussians.opacity.to(device=device, dtype=torch.float32).reshape(-1)
    viewmats = camera.world_to_camera.to(device=device, dtype=torch.float32).unsqueeze(0)
    Ks = camera.intrinsics.to(device=device, dtype=torch.float32).unsqueeze(0)
    H, W = int(camera.height), int(camera.width)

    origin_x=origin_y=0
    if camera.projection_window is not None:
        W,H,origin_x,origin_y=camera.projection_window
        Ks=Ks.clone();Ks[:,0,2]+=origin_x;Ks[:,1,2]+=origin_y

    radii, means2d, depths, conics, _comp = fully_fused_projection(
        means,
        None,
        quats,
        scales,
        viewmats,
        Ks,
        W,
        H,
        eps2d=eps2d,
        packed=False,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=0.0,
        sparse_grad=False,
        calc_compensations=False,
        ortho=False,
    )
    means2d = means2d[0]
    depths = depths[0]
    conics = conics[0]
    radii_f = radii[0].to(dtype=torch.float32)
    valid = radii_f > 0

    Q = torch.zeros(means.shape[0], 2, 2, device=device, dtype=torch.float32)
    Q[:, 0, 0] = conics[:, 0]
    Q[:, 0, 1] = Q[:, 1, 0] = conics[:, 1]
    Q[:, 1, 1] = conics[:, 2]

    out = dict(proj)
    for k, v in list(out.items()):
        if torch.is_tensor(v) and v.device != device:
            out[k] = v.to(device=device)

    out["u"] = means2d[:, 0]-origin_x
    out["v"] = means2d[:, 1]-origin_y
    out["Q"] = Q
    out["radius"] = radii_f
    out["valid"] = valid
    out["Z"] = depths
    out["opac"] = opac
    out["order"] = torch.argsort(depths)
    return out


def replace_primal_l_from_gsplat_rgb(
    out: TangentRenderOutput,
    gaussians: GaussianPrimitives,
    camera: CameraState,
    *,
    near_plane: float,
    eps: float,
) -> TangentRenderOutput:
    """Optional oracle hook. Not part of the direct production path."""
    from evroot.renderer.rgb_guard import note_rgb_render

    note_rgb_render("replace_primal_l_from_gsplat_rgb")
    from evroot.evaluation.dense_frame_oracle import rgb_to_log_luminance
    from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend

    backend = GsplatPrimalBackend(near_plane=near_plane, require_cuda=True)
    rgb = backend.render(gaussians, camera).rgb
    L = rgb_to_log_luminance(rgb, eps=eps)
    luma = LUMA.to(device=rgb.device, dtype=rgb.dtype)
    Y = (rgb * luma).sum(-1)
    # Re-express L_dot with gsplat denominator so L and L_dot share the same Y.
    Yd_src = out.dluminance_dt
    if Yd_src is None:
        Ld = out.dlog_luminance_dt.to(device=L.device, dtype=L.dtype)
        Yd = None
    else:
        Yd = Yd_src.to(device=Y.device, dtype=Y.dtype)
        Ld = Yd / (Y + eps)
    return TangentRenderOutput(
        log_luminance=L,
        dlog_luminance_dt=Ld,
        alpha=out.alpha.to(device=L.device) if out.alpha is not None else None,
        dalpha_dt=out.dalpha_dt.to(device=L.device) if out.dalpha_dt is not None else None,
        contributor_count=out.contributor_count.to(device=L.device)
        if out.contributor_count is not None
        else None,
        luminance=Y,
        dluminance_dt=Yd,
    )


class GsplatStyleTangentRasterizer:
    """Gsplat-aligned analytic tangent renderer (CPU torch or CUDA tensors)."""

    def __init__(
        self,
        luminance_epsilon: float = 1e-6,
        near_plane: float = 0.1,
        eps2d: float = 0.3,
        tau_max: float = 0.999,
        tile_margin: float = 0.0,
        use_gsplat_projection: bool = True,
        use_gsplat_primal_l: bool = False,
        **_kwargs,
    ):
        self.eps = float(luminance_epsilon)
        self.near_plane = float(near_plane)
        self.eps2d = float(eps2d)
        self.tau_max = float(tau_max)
        self.use_gsplat_projection = bool(use_gsplat_projection)
        self.use_gsplat_primal_l = bool(use_gsplat_primal_l)

    def __call__(
        self,
        gaussians: GaussianPrimitives,
        tangents: GaussianTangents,
        camera: CameraState,
        camera_tangent: CameraTangent,
        *,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> TangentRenderOutput:
        proj = project_with_tangents_gsplat_style(
            gaussians,
            tangents,
            camera,
            camera_tangent,
            near_plane=self.near_plane,
            eps2d=self.eps2d,
        )
        want_gsplat = self.use_gsplat_projection or self.use_gsplat_primal_l
        if want_gsplat and not torch.cuda.is_available():
            # CPU-only unit paths: pure torch gsplat-style math (no stock gsplat).
            self_use_proj = False
            self_use_L = False
        else:
            self_use_proj = self.use_gsplat_projection and torch.cuda.is_available()
            self_use_L = self.use_gsplat_primal_l and torch.cuda.is_available()

        if self_use_proj:
            proj = overlay_gsplat_projection_meta(
                proj,
                gaussians,
                camera,
                near_plane=self.near_plane,
                eps2d=self.eps2d,
            )
        out = composite_luminance_tangent_torch(
            proj,
            H=int(camera.height),
            W=int(camera.width),
            eps=self.eps,
            tau_max=self.tau_max,
            roi=roi,
        )
        if self_use_L:
            if roi is not None:
                raise ValueError("stock RGB primal replacement does not support ROI rendering")
            out = replace_primal_l_from_gsplat_rgb(
                out, gaussians, camera, near_plane=self.near_plane, eps=self.eps
            )
        return out
