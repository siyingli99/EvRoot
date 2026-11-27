"""Public API: render event signal (log-luminance) and analytic time tangent."""
from __future__ import annotations

from typing import Literal, Optional, Tuple, Union

from evroot.renderer.backend_registry import render_backend_key, resolve_backend
from evroot.renderer.render_types import (
    CameraState,
    CameraTangent,
    GaussianPrimitives,
    GaussianTangents,
    TangentRenderOutput,
)

# Legacy keys remain accepted alongside analytic_torch_cuda / analytic_fused_cuda.
BackendName = Literal[
    "reference",
    "cuda_tangent",
    "cuda_torch",
    "analytic_torch_cuda",
    "analytic_fused_cuda",
]


def render_event_signal_tangent(
    gaussians: GaussianPrimitives,
    tangents: GaussianTangents,
    camera: CameraState,
    camera_tangent: CameraTangent,
    *,
    backend: Union[BackendName, str] = "reference",
    luminance_epsilon: float = 1e-6,
    near_plane: float = 0.1,
    tile_margin: float = 0.0,
    require_cuda: bool = True,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> TangentRenderOutput:
    """Render log-luminance L and analytic L_dot for the event comparator.

    Backends
    --------
    reference:
        PyTorch CPU/GPU reference rasterizer (formal torch path).
    analytic_torch_cuda (legacy: cuda_torch):
        Same math on CUDA tensors with a GPU compositor (no custom .so).
        Retained as the readable diagnostic implementation.
    analytic_fused_cuda (legacy: cuda_tangent):
        Sidecar CUDA extension compositing kernel (projection still hybrid PyTorch).
        **Locked production path after ROI parity and Q-shape revalidation.**
    """
    key = render_backend_key(backend)
    resolve_backend(backend)
    from evroot.renderer.rgb_guard import forbid_production_rgb

    with forbid_production_rgb():
        return _render_event_signal_tangent_impl(
            gaussians,
            tangents,
            camera,
            camera_tangent,
            key=key,
            luminance_epsilon=luminance_epsilon,
            near_plane=near_plane,
            tile_margin=tile_margin,
            require_cuda=require_cuda,
            roi=roi,
        )


def _render_event_signal_tangent_impl(
    gaussians,
    tangents,
    camera,
    camera_tangent,
    *,
    key: str,
    luminance_epsilon: float,
    near_plane: float,
    tile_margin: float,
    require_cuda: bool,
    roi: Optional[Tuple[int, int, int, int]],
):
    if key == "reference":
        from evroot.renderer.reference_rasterizer import ReferenceTangentRasterizer

        return ReferenceTangentRasterizer(
            luminance_epsilon=luminance_epsilon,
            near_plane=near_plane,
            tile_margin=tile_margin,
        )(gaussians, tangents, camera, camera_tangent, roi=roi)

    if key == "cuda_torch":
        from evroot.renderer.cuda_tangent_rasterizer import CudaTorchTangentRasterizer

        return CudaTorchTangentRasterizer(
            luminance_epsilon=luminance_epsilon,
            near_plane=near_plane,
            require_cuda=require_cuda,
        )(gaussians, tangents, camera, camera_tangent, roi=roi)

    if key == "cuda_tangent":
        from evroot.renderer.cuda_tangent_rasterizer import CudaTangentRasterizer

        return CudaTangentRasterizer(
            luminance_epsilon=luminance_epsilon,
            near_plane=near_plane,
            require_cuda=require_cuda,
        )(gaussians, tangents, camera, camera_tangent, roi=roi)

    raise ValueError(f"unknown backend key={key!r}")
