"""Short-lived scene renderer that reuses projection for same-time ROI calls."""
from __future__ import annotations

from typing import Optional, Tuple
from collections import OrderedDict
import os

import torch

from evroot.renderer.backend_registry import render_backend_key
from evroot.renderer.event_signal_tangent import render_event_signal_tangent
from evroot.renderer.render_types import GaussianPrimitives, GaussianTangents


class SceneTangentRenderSession:
    """Render one scene while retaining only the latest prepared timestamp.

    The event-risk scheduler often asks for several packed ROIs at one time.
    Their Gaussian state, projection, and SH evaluation are identical.  A
    one-entry cache avoids repeating that work without retaining a long
    sequence of large projection tensors.
    """

    def __init__(
        self,
        scene,
        *,
        backend: str,
        near_plane: float,
        luminance_epsilon: float,
        require_cuda: bool = True,
        raster_mode: str = "tiled",
        tile_size: int = 16,
        probe_horizon: float = 5e-4,
        compile_projection: bool = True,
        max_prepared_cache_bytes: int = 128 * 1024 * 1024,
        max_prepared_cache_entries: int = 64,
        time_range=None,
        precision: Optional[str] = None,
    ) -> None:
        if os.environ.get('EVENTGS_SCENE_DEVICE')=='cuda' and hasattr(scene,'to_render_device'):
            scene=scene.to_render_device('cuda')
        self.scene = scene
        self.backend = str(backend)
        self.backend_key = render_backend_key(backend)
        self.near_plane = float(near_plane)
        self.luminance_epsilon = float(luminance_epsilon)
        self.require_cuda = bool(require_cuda)
        self._timestamp_key = None
        self._prepared = None
        self._prepared_cache = OrderedDict()
        self._max_prepared_cache_bytes = int(max_prepared_cache_bytes)
        self._max_prepared_cache_entries = int(max_prepared_cache_entries)
        self.prepared_cache_hits = 0
        self._fused = None
        self._static_cuda = None
        self._static_geometry_cuda = None
        self._part_counts = None
        self._part_static_geometry = None
        self._buffered_prim = None
        self._buffered_tang = None
        self._candidate_index=None
        self._precise_session = None
        self._precision_session_options = dict(backend=backend, near_plane=near_plane,
            luminance_epsilon=luminance_epsilon, require_cuda=require_cuda,
            raster_mode=raster_mode, tile_size=tile_size, probe_horizon=probe_horizon,
            compile_projection=compile_projection, max_prepared_cache_bytes=max_prepared_cache_bytes,
            max_prepared_cache_entries=3, time_range=time_range, precision='float64')
        if time_range is not None and os.environ.get('EVENTGS_SWEPT_CANDIDATES','0')=='1':
            from evroot.renderer.swept_candidate_index import SweptCandidateIndex
            self._candidate_index=SweptCandidateIndex(scene,*time_range,probe_horizon,near_plane)
        if self.backend_key == "cuda_tangent":
            from evroot.renderer.cuda_tangent_rasterizer import CudaTangentRasterizer

            self._fused = CudaTangentRasterizer(
                luminance_epsilon=self.luminance_epsilon,
                near_plane=self.near_plane,
                require_cuda=self.require_cuda,
                raster_mode=raster_mode,
                tile_size=tile_size,
                probe_horizon=probe_horizon,
                compile_projection=compile_projection,
                precision=precision,
            )

    def clear(self,*,keep_scene_buffers=False) -> None:
        if self._precise_session is not None:
            self._precise_session.clear(keep_scene_buffers=keep_scene_buffers)
        if self._candidate_index is not None:
            self._candidate_index.cache.clear()
            self._candidate_index.selections.clear()
        self._prepared_cache.clear()
        self._timestamp_key = None
        self._prepared = None
        if self._fused is not None:
            self._fused._previous_tile_index = None
        if not keep_scene_buffers:
            self._static_cuda = None
            self._static_geometry_cuda = None
            self._part_counts = None
            self._part_static_geometry = None
            self._buffered_prim = None
            self._buffered_tang = None

    @staticmethod
    def _cat_or_only(values):
        return values[0] if len(values) == 1 else torch.cat(values, dim=0)

    def _buffer_scene_parts(self, parts):
        """Keep static scene tensors on CUDA and update only moving geometry."""
        device = torch.device("cuda")

        def f32(value):
            return value.to(device=device, dtype=self._fused.dtype)

        counts = tuple(int(prim.means3d.shape[0]) for prim, _ in parts)
        rebuild = self._part_counts != counts or self._buffered_prim is None
        if rebuild:
            cuda_parts = []
            static_geometry = []
            freeze_actors = getattr(self.scene, "freeze_actors_at", None) is not None
            for prim, tang in parts:
                cuda_prim = GaussianPrimitives(
                    means3d=prim.means3d.to(device=device,dtype=torch.float64)
                        if self._fused.precision=='mixed' else f32(prim.means3d),
                    scales=f32(prim.scales),
                    rotations=f32(prim.rotations),
                    opacity=f32(prim.opacity),
                    sh_coeffs=f32(prim.sh_coeffs),
                    object_ids=prim.object_ids.to(device=device),
                )
                cuda_tang = GaussianTangents(
                    means3d_dt=f32(tang.means3d_dt),
                    scales_dt=f32(tang.scales_dt),
                    rotations_dt=f32(tang.rotations_dt),
                    opacity_dt=f32(tang.opacity_dt),
                    sh_coeffs_dt=f32(tang.sh_coeffs_dt),
                )
                cuda_parts.append((cuda_prim, cuda_tang))
                is_background = bool((prim.object_ids == -1).all())
                static_geometry.append(bool(is_background or freeze_actors))
            self._buffered_prim = GaussianPrimitives(
                means3d=self._cat_or_only([p.means3d for p, _ in cuda_parts]),
                scales=self._cat_or_only([p.scales for p, _ in cuda_parts]),
                rotations=self._cat_or_only([p.rotations for p, _ in cuda_parts]),
                opacity=self._cat_or_only([p.opacity for p, _ in cuda_parts]),
                sh_coeffs=self._cat_or_only([p.sh_coeffs for p, _ in cuda_parts]),
                object_ids=self._cat_or_only([p.object_ids for p, _ in cuda_parts]),
            )
            self._buffered_tang = GaussianTangents(
                means3d_dt=self._cat_or_only([t.means3d_dt for _, t in cuda_parts]),
                scales_dt=self._cat_or_only([t.scales_dt for _, t in cuda_parts]),
                rotations_dt=self._cat_or_only([t.rotations_dt for _, t in cuda_parts]),
                opacity_dt=self._cat_or_only([t.opacity_dt for _, t in cuda_parts]),
                sh_coeffs_dt=self._cat_or_only([t.sh_coeffs_dt for _, t in cuda_parts]),
            )
            self._part_counts = counts
            self._part_static_geometry = tuple(static_geometry)
            return self._buffered_prim, self._buffered_tang

        offset = 0
        with torch.no_grad():
            for (prim, tang), count, is_static in zip(
                parts, counts, self._part_static_geometry
            ):
                end = offset + count
                if not is_static:
                    self._buffered_prim.means3d[offset:end].copy_(
                        prim.means3d, non_blocking=False
                    )
                    self._buffered_prim.rotations[offset:end].copy_(
                        prim.rotations, non_blocking=False
                    )
                    self._buffered_tang.means3d_dt[offset:end].copy_(
                        tang.means3d_dt, non_blocking=False
                    )
                    self._buffered_tang.rotations_dt[offset:end].copy_(
                        tang.rotations_dt, non_blocking=False
                    )
                    if getattr(
                        self.scene, "interpolate_actor_visibility", False
                    ):
                        self._buffered_prim.opacity[offset:end].copy_(
                            prim.opacity, non_blocking=False
                        )
                        self._buffered_tang.opacity_dt[offset:end].copy_(
                            tang.opacity_dt, non_blocking=False
                        )
                offset = end
        return self._buffered_prim, self._buffered_tang

    def _reuse_static_cuda_attributes(self, prim, tang):
        """Retain checkpoint-constant attributes on CUDA across time queries."""
        if not (
            self.require_cuda
            and getattr(self.scene, "static_gaussian_attributes", False)
        ):
            return prim, tang
        if self._static_cuda is None:
            device = torch.device("cuda")

            def f32(value):
                return value.to(device=device, dtype=self._fused.dtype)

            self._static_cuda = (
                f32(prim.scales),
                f32(prim.opacity),
                f32(prim.sh_coeffs),
                prim.object_ids.to(device=device),
                f32(tang.scales_dt),
                f32(tang.opacity_dt),
                f32(tang.sh_coeffs_dt),
            )
        scales, opacity, sh, object_ids, scales_dt, opacity_dt, sh_dt = (
            self._static_cuda
        )
        means, rotations = prim.means3d, prim.rotations
        means_dt, rotations_dt = tang.means3d_dt, tang.rotations_dt
        if getattr(self.scene, "static_gaussian_geometry", False):
            if self._static_geometry_cuda is None:
                self._static_geometry_cuda = tuple(
                    v.to(device="cuda",dtype=torch.float64 if i==0 and self._fused.precision=='mixed' else self._fused.dtype)
                    for i,v in enumerate((means, rotations, means_dt, rotations_dt))
                )
            means, rotations, means_dt, rotations_dt = self._static_geometry_cuda
        if scales.shape != prim.scales.shape or sh.shape != prim.sh_coeffs.shape:
            raise RuntimeError(
                "Gaussian subset changed during one render session; clear the "
                "session before changing static attributes"
            )
        return (
            GaussianPrimitives(
                means3d=means,
                scales=scales,
                rotations=rotations,
                opacity=opacity,
                sh_coeffs=sh,
                object_ids=object_ids,
            ),
            GaussianTangents(
                means3d_dt=means_dt,
                scales_dt=scales_dt,
                rotations_dt=rotations_dt,
                opacity_dt=opacity_dt,
                sh_coeffs_dt=sh_dt,
            ),
        )

    def interval_support_tiles(self, t0, t1, *, changed_only=False):
        """Swept screen-space cubic support used only to allocate safety probes.

        This is a kinematic guard, not a theorem about arbitrary scene motion.
        A missing endpoint projection disables pruning conservatively.
        """
        keys=[round(float(t),12) for t in (t0,t1)]
        if any(k not in self._prepared_cache for k in keys):return None
        a,b=(self._prepared_cache[k][0] for k in keys)
        if a["u"].shape!=b["u"].shape:return None
        _,H,W,_,_=self._prepared_cache[keys[0]]
        tile=self._fused.tile_size;nx=(W+tile-1)//tile;ny=(H+tile-1)//tile;h=t1-t0
        radius=torch.maximum(a["radius"],b["radius"])+1.
        corners=[]
        for key in ("u","v"):
            controls=torch.stack((a[key],a[key]+h/3*a[key+"_dt"],
                                   b[key]-h/3*b[key+"_dt"],b[key]))
            corners.append((controls.amin(0)-radius,controls.amax(0)+radius))
        valid=(a["valid"]|b["valid"]) & torch.isfinite(radius+corners[0][0]+corners[1][0])
        x0=torch.floor(corners[0][0]/tile).clamp(0,nx).long()
        x1=torch.ceil(corners[0][1]/tile).clamp(0,nx).long()
        y0=torch.floor(corners[1][0]/tile).clamp(0,ny).long()
        y1=torch.ceil(corners[1][1]/tile).clamp(0,ny).long()
        valid &= (x1>x0)&(y1>y0)
        if changed_only:
            from evroot.renderer.tile_index import tile_bounds
            # Membership is compared by stable primitive identity, not rank.
            def by_identity(p):
                bound=tile_bounds(p,H,W,tile)
                out=bound.new_zeros((p['u'].numel(),4));out[p["order"]]=bound
                return out
            valid &= (by_identity(a)!=by_identity(b)).any(dim=-1) | (a["valid"]!=b["valid"])
        x0,x1,y0,y1=(v[valid] for v in (x0,x1,y0,y1))
        diff=torch.zeros((ny+1,nx+1),device=a["u"].device,dtype=torch.int32)
        one=torch.ones_like(x0,dtype=torch.int32)
        for yy,xx,val in ((y0,x0,one),(y1,x1,one),(y0,x1,-one),(y1,x0,-one)):
            diff.index_put_((yy,xx),val,accumulate=True)
        return (diff.cumsum(0).cumsum(1)[:ny,:nx]>0).reshape(-1)

    def _radiometric(self, out):
        """Shared display-to-irradiance response (identity unless EVENTGS_RADIOMETRY is set)."""
        from evroot.sensor.radiometry import apply, settings
        if settings()[0]=='none':return out
        from dataclasses import replace
        L,D=apply(out.log_luminance,out.dlog_luminance_dt,eps=self.luminance_epsilon)
        return replace(out,log_luminance=L,dlog_luminance_dt=D)

    def render_precise(self, timestamp, *, tile_ids=None):
        """Reevaluate the same GS scalar signal in FP64, without changing state.

        The controller invokes this only after its ordinary time budget is
        exhausted. It still checks event agreement and may reject the result.
        No RGB or observed event data enter this numerical fallback.
        """
        if self._fused is None or self._fused.raster_mode != 'tiled':
            raise ValueError('Precision reevaluation requires the tiled CUDA renderer')
        if self._fused.precision == 'float64':
            return self(timestamp, tile_ids=tile_ids)
        if self._precise_session is None:
            self._precise_session = SceneTangentRenderSession(self.scene, **self._precision_session_options)
        return self._precise_session(timestamp, tile_ids=tile_ids)

    def __call__(
        self, timestamp: float, roi: Optional[Tuple[int, int, int, int]] = None, *, tile_ids=None
    ):
        if self._fused is None:
            if tile_ids is not None:
                raise ValueError("sparse tiles require analytic_fused_cuda")
            prim, tang, cam, cam_tang = self.scene.sample_with_tangent(timestamp)
            return self._radiometric(render_event_signal_tangent(
                prim,
                tang,
                cam,
                cam_tang,
                backend=self.backend,
                near_plane=self.near_plane,
                luminance_epsilon=self.luminance_epsilon,
                require_cuda=self.require_cuda,
                roi=roi,
            ))

        # Sparse pre-projection candidates depend on the requested tiles as
        # well as time. A full projection still serves any subset at that time.
        source_indices=None;source_count=None
        candidate_key=None
        if self._candidate_index is not None and tile_ids is not None:
            candidate_key=tuple(sorted(tile_ids.detach().cpu().tolist()))
        key=(round(float(timestamp),12),candidate_key) if self._candidate_index is not None else round(float(timestamp),12)
        if candidate_key is not None and (round(float(timestamp),12),None) in self._prepared_cache:
            key=(round(float(timestamp),12),None)
        if key != self._timestamp_key and key in self._prepared_cache:
            self._prepared = self._prepared_cache.pop(key)
            self._prepared_cache[key] = self._prepared
            self._timestamp_key = key
            self.prepared_cache_hits += 1
        if key != self._timestamp_key:
            if (
                getattr(self.scene, "static_gaussian_attributes", False)
                and hasattr(self.scene, "sample_parts_with_tangent")
            ):
                parts, cam, cam_tang = self.scene.sample_parts_with_tangent(timestamp)
                if not parts:
                    prim, tang, cam, cam_tang = self.scene.sample_with_tangent(
                        timestamp
                    )
                    prim, tang = self._reuse_static_cuda_attributes(prim, tang)
                else:
                    prim, tang = self._buffer_scene_parts(parts)
            else:
                prim, tang, cam, cam_tang = self.scene.sample_with_tangent(timestamp)
                prim, tang = self._reuse_static_cuda_attributes(prim, tang)
            if self._candidate_index is not None:
                # Dynamic adapters do not use the static CUDA attribute cache.
                # Their candidate indices and gathered tensors must still live
                # on the query device before pre-projection selection.
                if self.require_cuda and prim.means3d.device.type!='cuda':
                    from dataclasses import replace
                    prim=replace(prim,**{name:value.cuda() for name,value in vars(prim).items()})
                    tang=replace(tang,**{name:value.cuda() for name,value in vars(tang).items()})
                source_count=len(prim.means3d)
                source_indices=self._candidate_index.select(prim,timestamp,tile_ids,self._fused.tile_size,tile_key=candidate_key)
                if source_indices is not None:
                    from dataclasses import replace
                    prim=replace(prim,**{name:value[source_indices] for name,value in vars(prim).items()})
                    tang=replace(tang,**{name:value[source_indices] for name,value in vars(tang).items()})
            self._prepared = self._fused.prepare(prim, tang, cam, cam_tang,
                source_indices=source_indices,source_count=source_count)
            if self._max_prepared_cache_entries > 1:
                # Opacity tensors may alias the in-place actor scene buffer.
                for name in ("opac", "opac_dt"):
                    self._prepared[0][name] = self._prepared[0][name].clone()
            self._timestamp_key = key
            self._prepared_cache[key] = self._prepared
        result = self._radiometric(self._fused.render_prepared(self._prepared, roi=roi, tile_ids=tile_ids))
        def estimate_bytes(prepared):
            total=0
            for value in prepared[0].values():
                if isinstance(value,torch.Tensor):total += value.numel()*value.element_size()
                elif hasattr(value,"indices") and hasattr(value,"offsets"):
                    total += value.indices.numel()*value.indices.element_size()+value.offsets.numel()*value.offsets.element_size()
            return total
        while len(self._prepared_cache)>1 and (
            len(self._prepared_cache)>self._max_prepared_cache_entries or
            sum(estimate_bytes(p) for p in self._prepared_cache.values())>self._max_prepared_cache_bytes):
            self._prepared_cache.popitem(last=False)
        return result
