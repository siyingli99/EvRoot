#!/usr/bin/env python3
"""Shared numerical-oracle and event-integration helpers.

Baselines vs dense gsplat oracle; thresholds frozen from calibration windows.
Does not retune matcher / event thresholds / Gaussian subset.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _build_scene(cfg, *, width, height, mode, start, duration):
    from evroot.adapters.gaussian_subset import GaussianSubset
    from evroot.adapters.pandaset_scene import PandasetSceneAdapter

    sc = cfg["scene"]
    sub = cfg.get("subset", {})
    subset = GaussianSubset.load(
        ROOT / sub.get("real_ego_subset_dir", "data/subsets/pandaset/095") / "actor"
    )
    scene = PandasetSceneAdapter.from_checkpoint(
        ROOT / sc["checkpoint"],
        width=width,
        height=height,
        device="cpu",
        frame_dt=float(sc.get("frame_dt", 0.1)),
        actors_enabled=True,
        start_time=start,
        duration=duration,
        motion_bundle_path=ROOT / sc["motion_bundle"],
        sh_degree=int(cfg.get("appearance", {}).get("sh_degree", 3)),
        appearance_mode=str(cfg.get("appearance", {}).get("mode", "dc_only")),
    )
    if subset.metadata.get("selected_actor_id") is not None:
        scene.selected_actor_ids = [int(subset.metadata["selected_actor_id"])]
    if mode == "actor_only":
        actor_uids = [u for u in subset.uids if u.node_type == "actor"]
        scene = scene.with_subset(
            GaussianSubset(uids=actor_uids, metadata={"role": "actor_only"})
        ).with_counterfactual(freeze_camera_at=start, freeze_actors_at=None)
    else:
        scene = scene.with_subset(subset)
    return scene


def _to_cuda(prim, cam):
    return (
        type(prim)(
            means3d=prim.means3d.cuda(),
            scales=prim.scales.cuda(),
            rotations=prim.rotations.cuda(),
            opacity=prim.opacity.cuda(),
            sh_coeffs=prim.sh_coeffs.cuda(),
            object_ids=prim.object_ids.cuda(),
        ),
        type(cam)(
            timestamp=cam.timestamp,
            width=cam.width,
            height=cam.height,
            intrinsics=cam.intrinsics.cuda(),
            world_to_camera=cam.world_to_camera.cuda(),
            projection_window=cam.projection_window,
        ),
    )


def _oracle(scene, start, end, dt_ref, W, H, Cp, Cn, eps, near, *, phase_seed=None,phase_origin=(0,0)):
    import torch
    from evroot.evaluation.dense_frame_oracle import events_from_log_sequence, rgb_to_log_luminance
    from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend

    backend_g = GsplatPrimalBackend(near_plane=near, require_cuda=True)
    from evroot.renderer.scene_primal_session import ScenePrimalRenderSession
    primal_session=ScenePrimalRenderSession(scene,backend_g)
    from evroot.evaluation.time_grid import regular_time_grid
    times=regular_time_grid(start,end,dt_ref).tolist()
    frames = []
    for t in times:
        frames.append(rgb_to_log_luminance(primal_session(t).rgb, eps=eps).detach().cpu())
    reference=None
    if phase_seed is not None:
        from evroot.sensor.initial_phase import phase_reference
        reference=phase_reference(frames[0],Cp,Cn,seed=phase_seed,origin=phase_origin)
    return events_from_log_sequence(torch.stack(frames, 0), times, contrast_positive=Cp,
        contrast_negative=Cn,initial_reference=reference)


def _match(pred, ref, dt_ref):
    from evroot.evaluation.event_matching import default_time_tolerance, match_events

    tol = default_time_tolerance(dt_ref)
    primary = match_events(pred, ref, time_tolerance=tol, protocol="maximum_v2")
    alt = match_events(pred, ref, time_tolerance=tol, protocol="greedy_v1")
    primary["f1_greedy_v1"] = alt["f1"]
    primary["timestamp_p95_greedy_v1"] = alt["timestamp_p95"]
    primary["n_matched_greedy_v1"] = alt["n_matched"]
    return primary


def _run_fixed_euler(scene, start, end, W, H, Cp, Cn, eps, dt, dt_ref, backend, out_dir):
    from evroot.io.event_reader import EventReader
    from evroot.pipeline import run_direct_simulation

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    run_direct_simulation(
        scene,
        out_dir,
        start_time=start,
        end_time=end,
        width=W,
        height=H,
        contrast_positive=Cp,
        contrast_negative=Cn,
        query_dt=dt,
        min_query_dt=dt_ref,
        luminance_epsilon=eps,
        renderer_backend=backend,
    )
    rt = time.time() - t0
    pred, _ = EventReader(out_dir / "events.h5").read()
    diag = json.loads((out_dir / "diagnostics.json").read_text())
    return pred, rt, diag


def _run_fixed_euler_memory(
    scene, start, end, Cp, Cn, eps, dt, dt_ref, backend, near
):
    """Fixed Euler baseline without serialization, for fair compute timing."""
    import torch
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    from evroot.sensor.comparator import ComparatorConfig, EventComparator
    from evroot.sensor.event_state import EventBatch, sort_events_stable

    session = SceneTangentRenderSession(
        scene,
        backend=backend,
        near_plane=near,
        luminance_epsilon=eps,
        require_cuda=True,
    )
    comparator = EventComparator(
        ComparatorConfig(
            contrast_positive=Cp,
            contrast_negative=Cn,
            max_events_per_pixel_per_step=16,
            min_query_dt=dt_ref,
            anchor_reconciliation=True,
            overflow_policy="recursive_split",
        )
    )
    parts = []
    state = None
    diagnostics = {
        "anchor_correction_count": 0,
        "overflow_splits": 0,
        "steps": 0,
        "max_events_in_pixel": 0,
    }
    t = float(start)
    t0 = time.perf_counter()
    while t < end - 1e-15:
        step = min(float(dt), float(end - t))
        out = session(t)
        # Keep the renderer's signal, but accumulate the numerical baseline's
        # recursive threshold memory at the same precision as the direct solver.
        L = out.log_luminance.detach().double()
        Ld = out.dlog_luminance_dt.detach().double()
        if state is None:
            state = comparator.initialize(L, t)
        events, state, diag = comparator.solve(L, Ld, state, t, step)
        if not events.empty():
            parts.append(events)
        diagnostics["anchor_correction_count"] += int(diag.anchor_correction_count)
        diagnostics["overflow_splits"] += int(bool(diag.overflow))
        diagnostics["max_events_in_pixel"] = max(
            diagnostics["max_events_in_pixel"], int(diag.max_events_in_pixel)
        )
        diagnostics["steps"] += 1
        t += step
    pred = (
        sort_events_stable(EventBatch.concat(parts))
        if parts
        else EventBatch(
            x=torch.empty(0, dtype=torch.int32),
            y=torch.empty(0, dtype=torch.int32),
            t=torch.empty(0, dtype=torch.float64),
            p=torch.empty(0, dtype=torch.int8),
        )
    )
    return pred, time.perf_counter() - t0, diagnostics


def _run_adaptive_hermite(scene, start, end, cfg_ad, backend, near, eps, Cp, Cn):
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    from evroot.time_models.adaptive import adaptive_config_from_mapping, adaptive_hermite_simulate
    from evroot.time_models.tiled_adaptive import adaptive_tiled_hermite_simulate

    session = SceneTangentRenderSession(
        scene,
        backend=backend,
        near_plane=near,
        luminance_epsilon=eps,
        require_cuda=True,
    )

    def render(t: float, roi=None):
        out = session(t, roi)
        # The adaptive scheduler performs many small reductions and branch
        # decisions. Keeping its state on CPU avoids repeated CUDA scalar
        # synchronizations; rendering and projection remain on CUDA.
        return (
            out.log_luminance.detach().cpu(),
            out.dlog_luminance_dt.detach().cpu(),
        )

    acfg = adaptive_config_from_mapping(
        cfg_ad, contrast_positive=Cp, contrast_negative=Cn, strict="fail_on_unresolved" in cfg_ad
    )
    t0 = time.time()
    if acfg.spatial_refinement == "event_risk_tiles_v1":
        ev, _, diag = adaptive_tiled_hermite_simulate(
            lambda t: render(t),
            lambda t, roi: render(t, roi),
            start_time=start,
            end_time=end,
            cfg=acfg,
        )
    elif acfg.spatial_refinement == "off":
        ev, _, diag = adaptive_hermite_simulate(
            render, start_time=start, end_time=end, cfg=acfg
        )
    else:
        raise ValueError(f"unknown spatial_refinement={acfg.spatial_refinement!r}")
    return ev, time.time() - t0, diag


def _run_event_time(scene, start, end, cfg_event, backend, near, eps, Cp, Cn, *, phase_seed=None,phase_origin=(0,0),phase_policy='two_sided'):
    """Run the v2 event-time controller while preserving benchmark I/O."""
    import torch

    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    from evroot.sensor.event_state import EventBatch
    from evroot.time_models.event_time import EventTimeConfig, simulate_event_time

    from evroot.renderer.backend_registry import resolve_backend

    if resolve_backend(backend) != "analytic_fused_cuda":
        raise ValueError("event-time inference requires analytic_fused_cuda")
    params = dict(cfg_event)
    params["contrast_positive"] = float(Cp)
    params["contrast_negative"] = float(Cn)
    config = EventTimeConfig.from_mapping(params)
    if phase_policy not in {'two_sided','directional'} or (phase_policy=='directional' and phase_seed is None):
        raise ValueError('Directional phase prior requires a fixed seed')
    setup_started=time.perf_counter()
    session = SceneTangentRenderSession(
        scene,
        backend=backend,
        near_plane=near,
        luminance_epsilon=eps,
        require_cuda=True,
        raster_mode="tiled",
        tile_size=config.tile_size,
        probe_horizon=config.base_dt,
        time_range=(start,end),
        compile_projection=__import__('os').environ.get('EVENTGS_COMPILE_PROJECTION', '0') == '1',
    )
    initial = session(start)
    initial_state=None
    if phase_seed is not None:
        from evroot.sensor.initial_phase import phase_reference
        from evroot.sensor.event_state import EventState
        initial_state=EventState(phase_reference(initial.log_luminance,Cp,Cn,seed=phase_seed,origin=phase_origin,
            direction=initial.dlog_luminance_dt if phase_policy=='directional' else None),
            torch.full_like(initial.log_luminance,start,dtype=torch.float64),True)
    torch.cuda.synchronize()
    setup_wall=time.perf_counter()-setup_started
    before = time.perf_counter()
    events, _, diagnostics = simulate_event_time(
        session,
        start_time=start,
        end_time=end,
        cfg=config,
        initial_output=initial,
        initial_state=initial_state,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - before
    # This caller rendered a fresh sensor initialization before the timer.
    # Billing it in both total and excluded initialization preserves the
    # amortized Q, while making the raw query counters truthful.
    diagnostics.n_queries+=1
    diagnostics.n_initialization_queries+=1
    diagnostics.n_full_frame_renders+=1
    diagnostics.endpoint_query_ffe+=1.
    diagnostics.initialization_query_ffe+=1.
    diagnostics.renderer_setup_wall_s=setup_wall
    events = EventBatch(
        events.x.detach().cpu(),
        events.y.detach().cpu(),
        events.t.detach().cpu(),
        events.p.detach().cpu(),
    )
    return events, elapsed, diagnostics


def _run_fixed_hermite(scene, start, end, base_dt, backend, near, eps, Cp, Cn):
    import torch
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    from evroot.sensor.event_state import EventBatch, EventState, sort_events_stable
    from evroot.time_models.gpu_hermite import solve_hermite_gpu
    session=SceneTangentRenderSession(scene,backend=backend,near_plane=near,luminance_epsilon=eps,
        compile_projection=__import__('os').environ.get('EVENTGS_COMPILE_PROJECTION','0')=='1')
    out=session(start)
    state = EventState(
        reference_signal=out.log_luminance.double().clone(),
        last_event_time=torch.full_like(out.log_luminance,float(start),dtype=torch.float64),
        initialized=True,
    )
    parts = []
    torch.cuda.synchronize();t0w=time.perf_counter()
    n=int(math.ceil((end-start)/base_dt-1e-10))
    for k in range(n):
        t=start+k*base_dt;t1=min(end,start+(k+1)*base_dt)
        next_out=session(t1)
        res=solve_hermite_gpu(out.log_luminance,out.dlog_luminance_dt,next_out.log_luminance,
            next_out.dlog_luminance_dt,state,t,t1,contrast_positive=Cp,contrast_negative=Cn,
            max_events_per_pixel=4096,complete_polynomial=True,sort_output=False)
        if res.unresolved:raise RuntimeError('Fixed Hermite event capacity exhausted')
        state = EventState(res.reference_signal, res.last_event_time, True)
        if not res.events.empty():
            parts.append(res.events)
        out=next_out
    ev = sort_events_stable(EventBatch.concat(parts)) if parts else EventBatch(
        x=torch.empty(0, dtype=torch.int32),
        y=torch.empty(0, dtype=torch.int32),
        t=torch.empty(0, dtype=torch.float64),
        p=torch.empty(0, dtype=torch.int8),
    )
    torch.cuda.synchronize();elapsed=time.perf_counter()-t0w
    ev=EventBatch(**{k:getattr(ev,k).cpu() for k in ('x','y','t','p')})
    return ev, elapsed, n+1
