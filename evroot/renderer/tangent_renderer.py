from __future__ import annotations

from typing import Optional

from evroot.renderer.reference_rasterizer import ReferenceTangentRasterizer
from evroot.renderer.render_types import (
    CameraState,
    CameraTangent,
    GaussianPrimitives,
    GaussianTangents,
    TangentRenderOutput,
)


class TangentRenderer:
    """Facade over reference / analytic_torch_cuda / analytic_fused_cuda backends."""

    def __init__(
        self,
        backend: str = "reference",
        luminance_epsilon: float = 1e-6,
        **kwargs,
    ):
        from evroot.renderer.backend_registry import render_backend_key, resolve_backend
        from evroot.renderer.event_signal_tangent import render_event_signal_tangent

        self.backend = backend
        self.eps = luminance_epsilon
        canon = resolve_backend(backend)
        render_key = render_backend_key(backend)
        self._render = render_event_signal_tangent
        self._backend = render_key
        self._canonical = canon
        self._kwargs = dict(kwargs)
        self._kwargs.setdefault("luminance_epsilon", luminance_epsilon)
        # Keep reference impl attribute for tests that introspect
        if render_key == "reference":
            self._impl = ReferenceTangentRasterizer(luminance_epsilon=luminance_epsilon, **kwargs)
        else:
            self._impl = None

    def __call__(
        self,
        gaussians: GaussianPrimitives,
        tangents: GaussianTangents,
        camera: CameraState,
        camera_tangent: CameraTangent,
    ) -> TangentRenderOutput:
        if self._impl is not None:
            return self._impl(gaussians, tangents, camera, camera_tangent)
        return self._render(
            gaussians,
            tangents,
            camera,
            camera_tangent,
            backend=self._backend,  # type: ignore[arg-type]
            **self._kwargs,
        )
