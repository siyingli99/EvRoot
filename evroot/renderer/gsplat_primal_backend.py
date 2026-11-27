"""Stock gsplat primal RGB backend for the formal GPU path.

CheckpointGaussianBank remains a reference/CPU bank only — do not treat it as
the formal gsplat renderer. This backend calls ``gsplat.rasterization`` directly
on CUDA with no silent CPU fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor

from evroot.renderer.render_types import CameraState, GaussianPrimitives
from evroot.renderer.gsplat_style_tangent import GSPLAT_TILE_SIZE


@dataclass
class GsplatPrimalOutput:
    rgb: Tensor  # [H, W, 3]
    alpha: Tensor  # [H, W]
    meta: Dict[str, Any]


class GsplatPrimalBackend:
    """Thin wrapper around stock gsplat rasterization (primal RGB only)."""

    def __init__(
        self,
        *,
        near_plane: float = 0.1,
        far_plane: float = 1e10,
        packed: bool = False,
        absgrad: bool = False,
        antialiased: bool = False,
        eps2d: float = 0.3,
        render_mode: str = "RGB",
        tile_size: int = GSPLAT_TILE_SIZE,
        require_cuda: bool = True,
    ):
        self.near_plane = float(near_plane)
        self.far_plane = float(far_plane)
        self.packed = bool(packed)
        self.absgrad = bool(absgrad)
        self.antialiased = bool(antialiased)
        self.eps2d = float(eps2d)
        self.render_mode = render_mode
        self.tile_size = int(tile_size)
        self.require_cuda = bool(require_cuda)

    def _import_rasterization(self):
        try:
            from gsplat import rasterization
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                "gsplat is required for GsplatPrimalBackend; no CPU fallback. "
                f"Import error: {e!r}"
            ) from e
        return rasterization

    def render(
        self,
        gaussians: GaussianPrimitives,
        camera: CameraState,
        *,
        colors: Optional[Tensor] = None,
        sh_degree: Optional[int] = None,
        backgrounds: Optional[Tensor] = None,
    ) -> GsplatPrimalOutput:
        from evroot.renderer.rgb_guard import note_rgb_render

        note_rgb_render("GsplatPrimalBackend.render")
        import os
        continuous=(os.environ.get('EVENTGS_RENDER_PRECISION','stock') in {'mixed','float64'} or
            os.environ.get('EVENTGS_SUPPORT_POLICY')=='smooth' or
            os.environ.get('EVENTGS_TRANSMITTANCE_POLICY','stock')!='stock')
        if camera.projection_window is not None and not continuous:
            from dataclasses import replace
            W,H,x,y=camera.projection_window
            K=camera.intrinsics.clone();K[0,2]+=x;K[1,2]+=y
            full=self.render(gaussians,replace(camera,width=W,height=H,intrinsics=K,projection_window=None),
                colors=colors,sh_degree=sh_degree,backgrounds=backgrounds)
            return GsplatPrimalOutput(full.rgb[y:y+camera.height,x:x+camera.width],
                full.alpha[y:y+camera.height,x:x+camera.width],{**full.meta,'native_crop':[x,y,camera.width,camera.height]})
        if continuous:
            if colors is not None or backgrounds is not None or sh_degree is not None:
                raise ValueError('Continuous RGB reference currently uses checkpoint SH and black background')
            if not hasattr(self, '_continuous'):
                from evroot.renderer.continuous_rgb import ContinuousRGBBackend
                self._continuous = ContinuousRGBBackend(self.near_plane, self.eps2d)
            return self._continuous.render(gaussians, camera)
        if self.require_cuda and not torch.cuda.is_available():
            raise RuntimeError("GsplatPrimalBackend requires CUDA; refusing CPU fallback")
        device = torch.device("cuda")
        # Fail loud if tensors are on CPU while requiring CUDA — move explicitly.
        means = gaussians.means3d.to(device=device, dtype=torch.float32)
        quats = gaussians.rotations.to(device=device, dtype=torch.float32)
        scales = gaussians.scales.to(device=device, dtype=torch.float32)
        opacities = gaussians.opacity.to(device=device, dtype=torch.float32).reshape(-1)
        if colors is None:
            sh = gaussians.sh_coeffs.to(device=device, dtype=torch.float32)
            if sh.ndim == 3 and sh.shape[1] == 1:
                # Repository compatibility representation: activated RGB.
                colors = sh[:, 0, :]
                sh_degree = None
            elif sh.ndim == 3:
                inferred = int(round(float(sh.shape[1]) ** 0.5)) - 1
                if (inferred + 1) ** 2 != int(sh.shape[1]):
                    raise ValueError(f"invalid SH coefficient shape={tuple(sh.shape)}")
                colors = sh
                sh_degree = inferred if sh_degree is None else int(sh_degree)
            else:
                colors = sh.reshape(means.shape[0], -1)[:, :3]
                sh_degree = None
        else:
            colors = colors.to(device=device, dtype=torch.float32)

        viewmats = camera.world_to_camera.to(device=device, dtype=torch.float32).unsqueeze(0)
        Ks = camera.intrinsics.to(device=device, dtype=torch.float32).unsqueeze(0)
        rasterization = self._import_rasterization()
        try:
            renders, alphas, info = rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=viewmats,
                Ks=Ks,
                width=int(camera.width),
                height=int(camera.height),
                near_plane=self.near_plane,
                far_plane=self.far_plane,
                packed=self.packed,
                absgrad=self.absgrad,
                eps2d=self.eps2d,
                sh_degree=sh_degree,
                rasterize_mode="antialiased" if self.antialiased else "classic",
                render_mode=self.render_mode,
                backgrounds=backgrounds,
                tile_size=self.tile_size,
            )
        except Exception as e:  # noqa: BLE001
            # Hard rule: never silently fall back to CPU reference.
            raise RuntimeError(f"gsplat CUDA rasterization failed (no CPU fallback): {e!r}") from e

        rgb = renders[0]
        if rgb.shape[-1] > 3:
            rgb = rgb[..., :3]
        rgb = rgb.clamp(0.0, 1.0)
        alpha = alphas[0].squeeze(-1)
        return GsplatPrimalOutput(
            rgb=rgb,
            alpha=alpha,
            meta={
                "info_keys": list(info.keys()) if isinstance(info, dict) else [],
                "tile_size": self.tile_size,
            },
        )


def render_primal_rgb(
    gaussians: GaussianPrimitives,
    camera: CameraState,
    **kwargs: Any,
) -> Tuple[Tensor, Tensor]:
    out = GsplatPrimalBackend(**{k: v for k, v in kwargs.items() if k in {
        "near_plane", "far_plane", "packed", "absgrad", "antialiased", "eps2d", "render_mode", "tile_size", "require_cuda"
    }}).render(gaussians, camera)
    return out.rgb, out.alpha
