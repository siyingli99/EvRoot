"""Hybrid GPU projection tangents + CUDA / torch compositing for analytic L_dot.

Sidecar only — does not modify gsplat site-packages.
Projection/compositing aligned to stock gsplat 1.3.0 classic conventions.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple
import os

import torch
from torch import Tensor

from evroot.renderer.gsplat_style_tangent import (
    ALPHA_EPS,
    GSPLAT_TILE_SIZE,
    composite_luminance_tangent_torch,
    overlay_gsplat_projection_meta,
    project_with_tangents_gsplat_style,
    replace_primal_l_from_gsplat_rgb,
)
from evroot.renderer.render_types import (
    CameraState,
    CameraTangent,
    GaussianPrimitives,
    GaussianTangents,
    TangentRenderOutput,
)


def _try_load_cuda_ext():
    try:
        from evroot.renderer.cuda import _C  # type: ignore

        return _C
    except Exception:
        pass
    try:
        import eventgs_cuda_tangent as _C  # type: ignore

        return _C
    except Exception:
        return None


def _composite_cuda_ext(
    proj: Dict[str, Tensor],
    *,
    H: int,
    W: int,
    eps: float,
    tau_max: float = 0.999,
    bg: float = 0.0,
    tile_size: int = GSPLAT_TILE_SIZE,
) -> TangentRenderOutput:
    ext = _try_load_cuda_ext()
    if ext is None:
        raise RuntimeError(
            "cuda_tangent extension not built; run "
            "`python evroot/renderer/cuda/setup.py build_ext --inplace` "
            "with CUDA_HOME set. No silent CPU fallback."
        )
    order = proj["order"]
    u = proj["u"][order].contiguous().float()
    v = proj["v"][order].contiguous().float()
    u_dt = proj["u_dt"][order].contiguous().float()
    v_dt = proj["v_dt"][order].contiguous().float()
    Q = proj["Q"][order].contiguous().float()
    Q_dt = proj["Q_dt"][order].contiguous().float()
    y = proj["y"][order].contiguous().float()
    y_dt = proj["y_dt"][order].contiguous().float()
    opac = proj["opac"][order].contiguous().float()
    opac_dt = proj["opac_dt"][order].contiguous().float()
    valid = proj["valid"][order].contiguous()
    radius = proj["radius"][order].contiguous().float()
    out = ext.composite_luminance_tangent(
        u,
        v,
        u_dt,
        v_dt,
        Q,
        Q_dt,
        y,
        y_dt,
        opac,
        opac_dt,
        valid,
        radius,
        H,
        W,
        int(tile_size),
        float(tau_max),
        float(bg),
        float(eps),
        float(ALPHA_EPS),
    )
    Y, Y_dt, alpha, dalpha, contrib = out
    L = torch.log(Y + eps)
    L_dt = Y_dt / (Y + eps)
    return TangentRenderOutput(
        log_luminance=L,
        dlog_luminance_dt=L_dt,
        alpha=alpha.clamp(0, 1),
        dalpha_dt=dalpha,
        contributor_count=contrib.to(torch.int32),
        luminance=Y,
        dluminance_dt=Y_dt,
    )


_COMPILED_PROJECT = None


def _compiled_project_function():
    """Compile the tensor-heavy analytic projection once per worker process."""
    global _COMPILED_PROJECT
    if _COMPILED_PROJECT is None:
        _COMPILED_PROJECT = torch.compile(
            project_with_tangents_gsplat_style,
            # Ordinary compiled outputs own their storage. CUDA graph replay
            # can overwrite projections retained by the time-query cache.
            mode="default",
            dynamic=True,
        )
    return _COMPILED_PROJECT


class _BaseCudaRasterizer:
    def __init__(
        self,
        *,
        luminance_epsilon: float = 1e-6,
        near_plane: float = 0.1,
        require_cuda: bool = True,
        eps2d: float = 0.3,
        tau_max: float = 0.999,
        use_gsplat_projection: bool = True,
        use_gsplat_primal_l: bool = False,
        compile_projection: bool = True,
        raster_mode: str = "tiled",
        tile_size: int = GSPLAT_TILE_SIZE,
        probe_horizon: float = 5e-4,
        precision: Optional[str] = None,
    ):
        self.eps = float(luminance_epsilon)
        self.async_transfers=os.environ.get('EVENTGS_ASYNC_TRANSFERS','0')=='1'
        self.precision = precision or os.environ.get('EVENTGS_RENDER_PRECISION', 'stock')
        if self.precision not in {'stock', 'mixed', 'float64'}:
            raise ValueError('EVENTGS_RENDER_PRECISION must be stock, mixed or float64')
        self.dtype = torch.float64 if self.precision == 'float64' else torch.float32
        self.smooth_support = os.environ.get('EVENTGS_SUPPORT_POLICY', 'stock') == 'smooth'
        from evroot.renderer.transmittance import transmittance_settings
        self.tail_policy, self.tail_epsilon = transmittance_settings()
        self.alpha_eps = float(os.environ.get('EVENTGS_ALPHA_EPS', '1e-5')) if self.smooth_support else ALPHA_EPS
        if not 0 < self.alpha_eps < .1:
            raise ValueError('Invalid support alpha epsilon')
        self.near_plane = float(near_plane)
        self.require_cuda = bool(require_cuda)
        self.eps2d = float(eps2d)
        self.tau_max = float(tau_max)
        self.use_gsplat_projection = bool(use_gsplat_projection)
        self.use_gsplat_primal_l = bool(use_gsplat_primal_l)
        self.compile_projection = bool(compile_projection)
        if raster_mode not in {"tiled", "legacy"}:
            raise ValueError(f"unknown raster_mode={raster_mode!r}")
        self.raster_mode = raster_mode
        if self.smooth_support and (raster_mode != 'tiled' or use_gsplat_primal_l):
            raise ValueError('Smooth support requires tiled compositing with its own consistent primal')
        if self.tail_policy and (raster_mode != 'tiled' or use_gsplat_primal_l):
            raise ValueError('Continuous transmittance requires tiled compositing with its own consistent primal')
        if int(tile_size) not in {8, 16}:
            raise ValueError("tiled CUDA rasterizer supports tile_size 8 or 16")
        self.tile_size = int(tile_size)
        self.probe_horizon = float(probe_horizon)
        self._previous_tile_index = None
        self.tile_index_builds = 0
        self.tile_index_reuses = 0

    def _prepare(
        self,
        gaussians: GaussianPrimitives,
        tangents: GaussianTangents,
        camera: CameraState,
        camera_tangent: CameraTangent,
    ) -> Tuple[Dict[str, Tensor], int, int, GaussianPrimitives, CameraState]:
        if self.require_cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA required for cuda tangent rasterizer — no CPU fallback")
        device = torch.device("cuda") if self.require_cuda else gaussians.means3d.device
        if not self.smooth_support and camera.projection_window is not None:
            _,_,origin_x,origin_y=camera.projection_window
            if origin_x%16 or origin_y%16:
                raise ValueError('Stock support requires a native ROI aligned to its 16-pixel parent tiles')
        depth_meta=None
        active_sort=os.environ.get('EVENTGS_ACTIVE_DEPTH_SORT','0')=='1' and self.precision=='mixed'
        if self.precision=='mixed':
            from evroot.renderer.gsplat_style_tangent import stable_depth_order
            depth_meta=stable_depth_order(gaussians,camera,device,sort=not active_sort)

        def _to(t: Tensor) -> Tensor:
            return t.to(device=device, dtype=self.dtype,non_blocking=self.async_transfers)

        gaussians = GaussianPrimitives(
            means3d=_to(gaussians.means3d),
            scales=_to(gaussians.scales),
            rotations=_to(gaussians.rotations),
            opacity=_to(gaussians.opacity),
            sh_coeffs=_to(gaussians.sh_coeffs),
            object_ids=gaussians.object_ids.to(device=device),
        )
        tangents = GaussianTangents(
            means3d_dt=_to(tangents.means3d_dt),
            scales_dt=_to(tangents.scales_dt),
            rotations_dt=_to(tangents.rotations_dt),
            opacity_dt=_to(tangents.opacity_dt),
            sh_coeffs_dt=_to(tangents.sh_coeffs_dt),
        )
        camera = CameraState(
            timestamp=camera.timestamp,
            width=camera.width,
            height=camera.height,
            intrinsics=_to(camera.intrinsics),
            world_to_camera=_to(camera.world_to_camera),
            projection_window=camera.projection_window,
        )
        camera_tangent = CameraTangent(
            d_world_to_camera_dt=_to(camera_tangent.d_world_to_camera_dt)
        )
        project_fn = (
            _compiled_project_function()
            if self.compile_projection and device.type == "cuda"
            else project_with_tangents_gsplat_style
        )
        if os.environ.get('EVENTGS_FUSED_PROJECT','0')=='1':
            from evroot.renderer.fused_projection import project_gaussians_fused
            proj=project_gaussians_fused(gaussians,tangents,camera,camera_tangent,
                near_plane=self.near_plane,eps2d=self.eps2d,
                support_alpha_epsilon=self.alpha_eps if self.smooth_support else None,
                sort_depth=depth_meta is None)
        else:proj = project_fn(
            gaussians,
            tangents,
            camera,
            camera_tangent,
            near_plane=self.near_plane,
            eps2d=self.eps2d,
            support_alpha_epsilon=self.alpha_eps if self.smooth_support else None,
            elementwise_projection=os.environ.get('EVENTGS_PROJECTION_IMPL','matmul')=='elementwise',
            sort_depth=depth_meta is None,
        )
        if depth_meta is not None:
            proj['Z'],proj['order']=depth_meta
            if active_sort:
                from evroot.renderer.gsplat_style_tangent import active_depth_order
                proj['order']=active_depth_order(proj,proj['Z'],camera.height,camera.width)
        if self.use_gsplat_projection and self.precision == 'stock' and not self.smooth_support:
            proj = overlay_gsplat_projection_meta(
                proj,
                gaussians,
                camera,
                near_plane=self.near_plane,
                eps2d=self.eps2d,
            )
        return proj, int(camera.height), int(camera.width), gaussians, camera

    def _maybe_replace_primal(
        self,
        out: TangentRenderOutput,
        gaussians: GaussianPrimitives,
        camera: CameraState,
    ) -> TangentRenderOutput:
        if self.use_gsplat_primal_l:
            return replace_primal_l_from_gsplat_rgb(
                out, gaussians, camera, near_plane=self.near_plane, eps=self.eps
            )
        return out


class CudaTorchTangentRasterizer(_BaseCudaRasterizer):
    """Hybrid projection + torch GPU compositing (no custom extension)."""

    def __call__(
        self, gaussians, tangents, camera, camera_tangent, *, roi=None
    ) -> TangentRenderOutput:
        if self.smooth_support or self.tail_policy:
            raise ValueError('Continuous support/transmittance requires the CUDA tiled compositor')
        proj, H, W, gaussians, camera = self._prepare(
            gaussians, tangents, camera, camera_tangent
        )
        out = composite_luminance_tangent_torch(
            proj, H=H, W=W, eps=self.eps, tau_max=self.tau_max, roi=roi
        )
        return self._maybe_replace_primal(out, gaussians, camera)


class CudaTangentRasterizer(_BaseCudaRasterizer):
    """Hybrid projection + sidecar CUDA compositing kernel."""

    def prepare(self, gaussians, tangents, camera, camera_tangent, *, source_indices=None, source_count=None):
        """Prepare projection/SH tensors once for one or more ROI composites."""
        prepared=self._prepare(gaussians, tangents, camera, camera_tangent)
        if source_indices is not None:
            prepared[0]['source_indices']=source_indices
            prepared[0]['source_count']=source_count
        return prepared

    def render_prepared(self, prepared, *, roi=None, tile_ids=None) -> TangentRenderOutput:
        """Composite a full frame or tile-aligned ROI from prepared tensors."""
        proj, H, W, gaussians, camera = prepared
        if self.raster_mode == "tiled":
            return self._render_tiled(prepared, roi=roi, tile_ids=tile_ids)
        if tile_ids is not None:
            raise ValueError("sparse tile launches require tiled rasterization")
        if roi is not None:
            x0, y0, x1, y1 = (int(v) for v in roi)
            if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
                raise ValueError(f"invalid roi={roi} for image {W}x{H}")
            if (
                x0 % GSPLAT_TILE_SIZE != 0
                or y0 % GSPLAT_TILE_SIZE != 0
                or (x1 != W and x1 % GSPLAT_TILE_SIZE != 0)
                or (y1 != H and y1 % GSPLAT_TILE_SIZE != 0)
            ):
                raise ValueError(
                    "analytic_fused_cuda ROI must align to gsplat tile boundaries"
                )
            if self.use_gsplat_primal_l:
                raise ValueError(
                    "ROI is incompatible with full-frame gsplat primal replacement"
                )
            # Translating by whole tiles preserves gsplat candidate membership
            # while reusing the existing local-frame CUDA kernel unchanged.
            local_proj = dict(proj)
            local_proj["u"] = proj["u"] - float(x0)
            local_proj["v"] = proj["v"] - float(y0)
            out = _composite_cuda_ext(
                local_proj,
                H=y1 - y0,
                W=x1 - x0,
                eps=self.eps,
                tau_max=self.tau_max,
            )
        else:
            out = _composite_cuda_ext(
                proj, H=H, W=W, eps=self.eps, tau_max=self.tau_max
            )
        return self._maybe_replace_primal(out, gaussians, camera)

    def _render_tiled(self, prepared, *, roi=None, tile_ids=None):
        from evroot.renderer.tile_index import build_tile_index
        ext = _try_load_cuda_ext()
        if ext is None or not hasattr(ext, "composite_tiled"):
            raise RuntimeError("Rebuild evroot CUDA extension: composite_tiled is missing")
        if getattr(ext, 'TILE_INDEX_ABI', None) != 5:
            raise RuntimeError('Rebuild evroot CUDA extension: parent tile index ABI changed')
        if getattr(ext, 'VISIBILITY_SIGNATURE_ABI', None) != 1:
            raise RuntimeError('Rebuild evroot CUDA extension: weak visibility signature changed')
        proj, H, W, gaussians, camera = prepared
        tile = self.tile_size
        nx, ny = (W+tile-1)//tile, (H+tile-1)//tile
        if "tile_packed" not in proj:
            order = proj["order"]
            if 'packed_projection' in proj:packed=proj['packed_projection']
            else:
                Q, Qd = proj["Q"], proj["Q_dt"]
                packed = torch.stack([proj["u"], proj["v"], proj["u_dt"], proj["v_dt"],
                                  Q[:,0,0], Q[:,0,1], Q[:,1,1], Qd[:,0,0], Qd[:,0,1], Qd[:,1,1],
                                  proj["y"], proj["y_dt"], proj["opac"].reshape(-1),
                                  proj["opac_dt"].reshape(-1)], dim=-1)
            proj["tile_packed"] = packed[order].to(self.dtype).contiguous()
        if roi is not None:
            if tile_ids is not None:
                raise ValueError("pass roi or tile_ids, not both")
            x0,y0,x1,y1 = map(int, roi)
            if not (0<=x0<x1<=W and 0<=y0<y1<=H):
                raise ValueError(f"invalid roi={roi}")
            if x0%tile or y0%tile or (x1!=W and x1%tile) or (y1!=H and y1%tile):
                raise ValueError("ROI must align to tile boundaries")
            xx=torch.arange(x0//tile,(x1+tile-1)//tile,device=proj["u"].device)
            yy=torch.arange(y0//tile,(y1+tile-1)//tile,device=xx.device)
            tile_ids=(yy[:,None]*nx+xx[None,:]).reshape(-1)
        elif tile_ids is None:
            tile_ids=torch.arange(nx*ny,device=proj["u"].device)
        tile_ids=tile_ids.to(device=proj["u"].device,dtype=torch.int64).contiguous()
        if tile_ids.ndim!=1:
            raise ValueError("tile_ids must be one-dimensional")
        if tile_ids.numel() and (int(tile_ids.min())<0 or int(tile_ids.max())>=nx*ny):
            raise ValueError("tile_ids out of sensor bounds")
        selected_parents=None
        if os.environ.get('EVENTGS_SPARSE_TILE_INDEX','0')=='1' and tile_ids.numel()<nx*ny:
            parent_nx=(W+15)//16
            selected_parents=torch.unique((tile_ids//nx*tile//16)*parent_nx+(tile_ids%nx*tile//16))
        index=proj.get('tile_index')
        if index is not None and index.selected_parents is not None:
            if selected_parents is None:
                index=None
            elif not bool(torch.isin(selected_parents,index.selected_parents).all()):
                selected_parents=torch.unique(torch.cat((selected_parents,index.selected_parents)))
                index=None
        if index is None:
            index,reused=build_tile_index(proj,H,W,tile,self._previous_tile_index,
                selected_parents=selected_parents)
            self._previous_tile_index=index
            self.tile_index_reuses+=int(reused)
            self.tile_index_builds+=int(not reused)
            proj['tile_index']=index
        identities=proj['source_indices'][proj['order']] if 'source_indices' in proj else proj['order']
        pruned='source_indices' in proj and len(proj['source_indices'])<proj['source_count']
        # Pre-projection pruning already requires the conservative full-scene
        # risk bound below. Do not compute a local count that we then discard.
        compute_potential=not (pruned and os.environ.get('EVENTGS_DEFER_PRUNED_POTENTIAL','0')=='1')
        values=ext.composite_tiled(proj["tile_packed"],identities.long().contiguous(),
                                  index.offsets,index.indices,tile_ids,H,W,tile,self.tau_max,0.,self.alpha_eps,self.probe_horizon,
                                  self.smooth_support,self.tail_policy,self.tail_epsilon,compute_potential)
        if roi is not None:
            values=[v[y0:y1,x0:x1] for v in values]
        Y,Yd,A,Ad,C,dom,sig,potential=values
        if pruned:
            # Omitted splats can change the first-order *risk cue*, even
            # though the geometric bound proves their actual contribution is
            # zero. Use an upper bound so sparse projection cannot suppress
            # an aliasing safety probe. This may add work in flat regions.
            potential=torch.full_like(potential,proj['source_count']+1)
        out=TangentRenderOutput(torch.log(Y+self.eps),Yd/(Y+self.eps),A.clamp(0,1),Ad,C,
                                Y,Yd,dom,sig,potential)
        if self.use_gsplat_primal_l and (roi is not None or tile_ids.numel()!=nx*ny):
            raise ValueError("sparse rendering cannot replace primal with a full RGB frame")
        return self._maybe_replace_primal(out,gaussians,camera)

    def __call__(
        self, gaussians, tangents, camera, camera_tangent, *, roi=None
    ) -> TangentRenderOutput:
        prepared = self.prepare(
            gaussians, tangents, camera, camera_tangent
        )
        return self.render_prepared(prepared, roi=roi)
