from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor

from evroot.renderer.render_types import (
    CameraState,
    CameraTangent,
    GaussianPrimitives,
    GaussianTangents,
    TangentRenderOutput,
)

C0 = 0.28209479177387814
LUMA = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float64)


def quat_to_rotmat(q: Tensor) -> Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    B = q.shape[0]
    R = torch.zeros(B, 3, 3, dtype=q.dtype, device=q.device)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def quat_to_rotmat_with_tangent(q: Tensor, dq: Tensor) -> Tuple[Tensor, Tensor]:
    """Batched quaternion rotation and exact directional derivative."""
    norm = q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    qn = q / norm
    dqn = (dq - qn * (qn * dq).sum(dim=-1, keepdim=True)) / norm
    w, x, y, z = qn.unbind(-1)
    dw, dx, dy, dz = dqn.unbind(-1)
    dww, dxx, dyy, dzz = 2 * w * dw, 2 * x * dx, 2 * y * dy, 2 * z * dz
    dwx = dw * x + w * dx
    dwy = dw * y + w * dy
    dwz = dw * z + w * dz
    dxy = dx * y + x * dy
    dxz = dx * z + x * dz
    dyz = dy * z + y * dz
    dR = torch.stack(
        [
            torch.stack([dww + dxx - dyy - dzz, 2 * (dxy - dwz), 2 * (dxz + dwy)], dim=-1),
            torch.stack([2 * (dxy + dwz), dww - dxx + dyy - dzz, 2 * (dyz - dwx)], dim=-1),
            torch.stack([2 * (dxz - dwy), 2 * (dyz + dwx), dww - dxx - dyy + dzz], dim=-1),
        ],
        dim=-2,
    )
    return quat_to_rotmat(qn), dR


def evaluate_sh_with_tangent(
    sh_coeffs: Tensor,
    sh_coeffs_dt: Tensor,
    dirs: Tensor,
    dirs_dt: Tensor,
    *, elementwise_reduction: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Evaluate direct RGB or gsplat degree-1/2/3 SH and its exact JVP.

    ``K==1`` is the repository's activated-RGB compatibility representation.
    ``K in {4, 9, 16}`` follows gsplat's coefficient order and applies its
    ``+0.5`` and lower clamp. Directions are expected to be unit length and
    ``dirs_dt`` the tangent of that normalized direction.
    """
    _N, K, _ = sh_coeffs.shape
    if K == 1:
        rgb = sh_coeffs[:, 0, :]
        rgb_dt = sh_coeffs_dt[:, 0, :]
        rgb_clamped = rgb.clamp(0.0, 1.0)
        active = (rgb > 0.0) & (rgb < 1.0)
        return rgb_clamped, torch.where(active, rgb_dt, torch.zeros_like(rgb_dt))
    if K not in (4, 9, 16):
        raise ValueError(f"SH coefficient count must be 1, 4, 9, or 16; got {K}")

    x, y, z = dirs.unbind(-1)
    dx, dy, dz = dirs_dt.unbind(-1)
    one = torch.ones_like(x)
    zero = torch.zeros_like(x)
    basis = [C0 * one]
    basis_dt = [zero]

    c1 = 0.48860251190292
    basis.extend((-c1 * y, c1 * z, -c1 * x))
    basis_dt.extend((-c1 * dy, c1 * dz, -c1 * dx))

    if K >= 9:
        z2 = z * z
        z2_dt = 2.0 * z * dz
        ftmp0b = -1.092548430592079 * z
        ftmp0b_dt = -1.092548430592079 * dz
        fc1 = x * x - y * y
        fc1_dt = 2.0 * x * dx - 2.0 * y * dy
        fs1 = 2.0 * x * y
        fs1_dt = 2.0 * (dx * y + x * dy)
        basis.extend(
            (
                0.5462742152960395 * fs1,
                ftmp0b * y,
                0.9461746957575601 * z2 - 0.3153915652525201,
                ftmp0b * x,
                0.5462742152960395 * fc1,
            )
        )
        basis_dt.extend(
            (
                0.5462742152960395 * fs1_dt,
                ftmp0b_dt * y + ftmp0b * dy,
                0.9461746957575601 * z2_dt,
                ftmp0b_dt * x + ftmp0b * dx,
                0.5462742152960395 * fc1_dt,
            )
        )

    if K >= 16:
        ftmp0c = -2.285228997322329 * z2 + 0.4570457994644658
        ftmp0c_dt = -2.285228997322329 * z2_dt
        ftmp1b = 1.445305721320277 * z
        ftmp1b_dt = 1.445305721320277 * dz
        fc2 = x * fc1 - y * fs1
        fc2_dt = dx * fc1 + x * fc1_dt - dy * fs1 - y * fs1_dt
        fs2 = x * fs1 + y * fc1
        fs2_dt = dx * fs1 + x * fs1_dt + dy * fc1 + y * fc1_dt
        p12 = z * (1.865881662950577 * z2 - 1.119528997770346)
        p12_dt = dz * (
            3.0 * 1.865881662950577 * z2 - 1.119528997770346
        )
        basis.extend(
            (
                -0.5900435899266435 * fs2,
                ftmp1b * fs1,
                ftmp0c * y,
                p12,
                ftmp0c * x,
                ftmp1b * fc1,
                -0.5900435899266435 * fc2,
            )
        )
        basis_dt.extend(
            (
                -0.5900435899266435 * fs2_dt,
                ftmp1b_dt * fs1 + ftmp1b * fs1_dt,
                ftmp0c_dt * y + ftmp0c * dy,
                p12_dt,
                ftmp0c_dt * x + ftmp0c * dx,
                ftmp1b_dt * fc1 + ftmp1b * fc1_dt,
                -0.5900435899266435 * fc2_dt,
            )
        )

    b = torch.stack(basis, dim=-1)
    bd = torch.stack(basis_dt, dim=-1)
    if elementwise_reduction:
        raw = (b[...,None]*sh_coeffs).sum(-2)+0.5
        raw_dt = (bd[...,None]*sh_coeffs).sum(-2)+(b[...,None]*sh_coeffs_dt).sum(-2)
    else:
        raw = torch.einsum("nk,nkc->nc", b, sh_coeffs) + 0.5
        raw_dt = torch.einsum("nk,nkc->nc", bd, sh_coeffs) + torch.einsum(
            "nk,nkc->nc", b, sh_coeffs_dt
        )
    active = raw > 0.0
    return raw.clamp_min(0.0), torch.where(active, raw_dt, torch.zeros_like(raw_dt))


class ReferenceTangentRasterizer:
    """PyTorch analytic tangent renderer aligned to stock gsplat classic primal.

    Uses gsplat-style projection and compositing; on CUDA, overlays stock
    gsplat ``fully_fused_projection`` and replaces primal L with gsplat RGB→logL
    so Method Full Go compares against the same oracle primal.
    """

    def __init__(
        self,
        luminance_epsilon: float = 1e-6,
        tau_max: float = 0.999,
        bg_luminance: float = 0.0,
        tile_margin: float = 0.0,
        near_plane: float = 0.1,
        eps2d: float = 0.3,
        use_gsplat_projection: bool = True,
        use_gsplat_primal_l: bool = False,
    ):
        from evroot.renderer.gsplat_style_tangent import GsplatStyleTangentRasterizer

        self.eps = luminance_epsilon
        self.tau_max = tau_max
        self.bg = bg_luminance
        self.tile_margin = tile_margin
        self.near_plane = float(near_plane)
        self.eps2d = float(eps2d)
        self._impl = GsplatStyleTangentRasterizer(
            luminance_epsilon=luminance_epsilon,
            near_plane=near_plane,
            eps2d=eps2d,
            tau_max=tau_max,
            tile_margin=tile_margin,
            use_gsplat_projection=use_gsplat_projection,
            use_gsplat_primal_l=use_gsplat_primal_l,
        )

    def __call__(
        self,
        gaussians: GaussianPrimitives,
        tangents: GaussianTangents,
        camera: CameraState,
        camera_tangent: CameraTangent,
        *,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> TangentRenderOutput:
        return self._impl(gaussians, tangents, camera, camera_tangent, roi=roi)
