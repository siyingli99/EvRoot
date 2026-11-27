"""Unit tests for cuda tangent sidecar (parity vs reference)."""
from __future__ import annotations

import pytest
import torch


def test_eight_pixel_launch_tiles_inherit_stock_gsplat_candidates():
    from evroot.renderer.tile_index import build_tile_index

    # Deliberately straddle several 16-pixel boundaries.  The 8-pixel launch
    # grid is a scheduling refinement and must not tighten gsplat's support.
    proj = {
        "u": torch.tensor([15.9, 24.1, 33.0]),
        "v": torch.tensor([7.9, 17.0, 28.1]),
        "radius": torch.tensor([2.0, 9.0, 4.0]),
        "valid": torch.ones(3, dtype=torch.bool),
        "order": torch.tensor([2, 0, 1]),
    }
    parent, _ = build_tile_index(proj, 40, 48, 16)
    child, _ = build_tile_index(proj, 40, 48, 8)
    parent_nx = 3
    child_nx = 6
    for parent_y in range(3):
        for parent_x in range(parent_nx):
            parent_id = parent_y * parent_nx + parent_x
            parent_values = parent.indices[parent.offsets[parent_id]:parent.offsets[parent_id + 1]]
            for child_y in range(parent_y * 2, min(parent_y * 2 + 2, 5)):
                for child_x in range(parent_x * 2, parent_x * 2 + 2):
                    child_id = child_y * child_nx + child_x
                    child_values = child.candidate_range(child_id)
                    assert torch.equal(parent_values, child_values)
    assert child.indices.numel() == parent.indices.numel()


@pytest.mark.cuda
def test_degree3_sh_values_match_gsplat():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from gsplat.cuda._wrapper import spherical_harmonics

    from evroot.renderer.reference_rasterizer import evaluate_sh_with_tangent

    torch.manual_seed(11)
    dirs = torch.randn(32, 3, device="cuda")
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    coeffs = torch.randn(32, 16, 3, device="cuda") * 0.1
    got, got_dt = evaluate_sh_with_tangent(
        coeffs, torch.zeros_like(coeffs), dirs, torch.zeros_like(dirs)
    )
    expected = (spherical_harmonics(3, dirs, coeffs) + 0.5).clamp_min(0.0)
    assert torch.allclose(got, expected, atol=2e-6, rtol=2e-6)
    assert torch.count_nonzero(got_dt) == 0


@pytest.mark.cuda
def test_cuda_torch_matches_reference_synthetic():
    pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
    from evroot.renderer.event_signal_tangent import render_event_signal_tangent

    scene = make_synthetic_moving_gaussian_scene(width=32, height=24, duration=0.05, device="cpu")
    prim, tang, cam, ct = scene.sample_with_tangent(0.02)
    ref = render_event_signal_tangent(prim, tang, cam, ct, backend="reference", near_plane=0.1)
    gpu = render_event_signal_tangent(
        prim, tang, cam, ct, backend="cuda_torch", near_plane=0.1, require_cuda=True
    )
    dL = (ref.log_luminance.cpu() - gpu.log_luminance.cpu()).abs()
    dLd = (ref.dlog_luminance_dt.cpu() - gpu.dlog_luminance_dt.cpu()).abs()
    assert float(dL.max()) < 1e-4
    assert float(dLd.max()) < 1e-3


@pytest.mark.cuda
def test_cuda_torch_roi_matches_full_sensor_crop():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
    from evroot.renderer.event_signal_tangent import render_event_signal_tangent

    scene = make_synthetic_moving_gaussian_scene(
        width=48, height=32, duration=0.05, device="cpu"
    )
    prim, tang, cam, ct = scene.sample_with_tangent(0.02)
    full = render_event_signal_tangent(
        prim,
        tang,
        cam,
        ct,
        backend="analytic_torch_cuda",
        near_plane=0.1,
        require_cuda=True,
    )
    roi = (16, 8, 48, 24)
    crop = render_event_signal_tangent(
        prim,
        tang,
        cam,
        ct,
        backend="analytic_torch_cuda",
        near_plane=0.1,
        require_cuda=True,
        roi=roi,
    )
    x0, y0, x1, y1 = roi
    assert torch.equal(crop.log_luminance, full.log_luminance[y0:y1, x0:x1])
    assert torch.equal(
        crop.dlog_luminance_dt, full.dlog_luminance_dt[y0:y1, x0:x1]
    )


@pytest.mark.cuda
def test_cuda_extension_or_skip():
    pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from evroot.renderer.cuda import available

    if not available():
        pytest.skip("eventgs_cuda_tangent extension not built")

    from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
    from evroot.renderer.event_signal_tangent import render_event_signal_tangent

    scene = make_synthetic_moving_gaussian_scene(width=32, height=24, duration=0.05, device="cpu")
    prim, tang, cam, ct = scene.sample_with_tangent(0.02)
    ref = render_event_signal_tangent(prim, tang, cam, ct, backend="reference", near_plane=0.1)
    out = render_event_signal_tangent(
        prim, tang, cam, ct, backend="cuda_tangent", near_plane=0.1, require_cuda=True
    )
    assert float((ref.log_luminance.cpu() - out.log_luminance.cpu()).abs().max()) < 1e-3
    assert float((ref.dlog_luminance_dt.cpu() - out.dlog_luminance_dt.cpu()).abs().max()) < 5e-3


@pytest.mark.cuda
def test_cuda_extension_tile_roi_matches_full_crop():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
    from evroot.renderer.cuda import available
    from evroot.renderer.event_signal_tangent import render_event_signal_tangent

    if not available():
        pytest.skip("eventgs_cuda_tangent extension not built")
    scene = make_synthetic_moving_gaussian_scene(
        width=48, height=32, duration=0.05, device="cpu"
    )
    prim, tang, cam, ct = scene.sample_with_tangent(0.02)
    full = render_event_signal_tangent(
        prim,
        tang,
        cam,
        ct,
        backend="analytic_fused_cuda",
        near_plane=0.1,
        require_cuda=True,
    )
    roi = (16, 0, 48, 16)
    crop = render_event_signal_tangent(
        prim,
        tang,
        cam,
        ct,
        backend="analytic_fused_cuda",
        near_plane=0.1,
        require_cuda=True,
        roi=roi,
    )
    x0, y0, x1, y1 = roi
    assert torch.equal(crop.log_luminance, full.log_luminance[y0:y1, x0:x1])
    assert torch.equal(
        crop.dlog_luminance_dt, full.dlog_luminance_dt[y0:y1, x0:x1]
    )


@pytest.mark.cuda
def test_scene_session_reuses_same_timestamp_projection():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
    from evroot.renderer.cuda import available
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession

    if not available():
        pytest.skip("eventgs_cuda_tangent extension not built")

    class CountingScene:
        def __init__(self, wrapped):
            self.wrapped = wrapped
            self.calls = 0

        def sample_with_tangent(self, timestamp):
            self.calls += 1
            return self.wrapped.sample_with_tangent(timestamp)

    scene = CountingScene(
        make_synthetic_moving_gaussian_scene(
            width=48, height=32, duration=0.05, device="cpu"
        )
    )
    session = SceneTangentRenderSession(
        scene,
        backend="analytic_fused_cuda",
        near_plane=0.1,
        luminance_epsilon=1e-6,
    )
    full = session(0.02)
    crop = session(0.02, (16, 0, 48, 16))
    assert scene.calls == 1
    assert torch.equal(crop.log_luminance, full.log_luminance[:16, 16:48])
    session(0.021)
    assert scene.calls == 2


@pytest.mark.cuda
def test_eight_pixel_tiles_match_sixteen_pixel_tiles():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
    from evroot.renderer.cuda_tangent_rasterizer import CudaTangentRasterizer

    scene = make_synthetic_moving_gaussian_scene(width=48, height=32, duration=.05, device="cpu")
    prim, tang, cam, cam_tang = scene.sample_with_tangent(.02)
    a = CudaTangentRasterizer(tile_size=16, compile_projection=False)(prim,tang,cam,cam_tang)
    b = CudaTangentRasterizer(tile_size=8, compile_projection=False)(prim,tang,cam,cam_tang)
    assert torch.equal(a.log_luminance, b.log_luminance)
    assert torch.equal(a.dlog_luminance_dt, b.dlog_luminance_dt)
    assert torch.equal(a.visibility_signature, b.visibility_signature)
