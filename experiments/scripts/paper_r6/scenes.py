"""Scene recipes shared by EvRoot entry points and external simulators (TIDES).

A recipe is a small JSON-able dict; build_scene(recipe) returns exactly the scene the
EvRoot entry point uses for the same cell, so every simulator consumes one signal.
  synthetic: {"kind": "synthetic", "scene", "mode", "start", "duration", "width", "height"}
  m3ed:      {"kind": "m3ed", "checkpoint", "trajectory", "roi", "observation_support", "warm", "end"}
  m3ed_base: {"kind": "m3ed_base", "checkpoint", "trajectory", "roi", "warm", "end"}   (sim-to-real segments)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_scene(r):
    kind = r['kind']
    if kind == 'synthetic':
        import experiments.scripts.validate_inference as vi
        return vi.build_scene(ROOT, r['scene'], r['mode'], r['start'], r['duration'], r['width'], r['height'], full_scene=True)
    from evroot.adapters.static_gsplat_scene import StaticGsplatSceneAdapter
    scene = StaticGsplatSceneAdapter.from_checkpoint(r['checkpoint'], r['trajectory'], width=1280, height=720).crop_camera(*r['roi'])
    if kind == 'm3ed' and r.get('observation_support'):
        from evroot.adapters.observation_support import observation_supported
        scene, _ = observation_supported(scene)
    if kind in ('m3ed', 'm3ed_base'):
        return scene.with_swept_support(r['warm'], r['end'])
    raise ValueError(kind)


def make_session(scene, s, start, end):
    """s: {"near_plane", "luminance_epsilon", "tile_size", "compile_projection"} (same as the direct method)."""
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    kw = dict(backend='analytic_fused_cuda', near_plane=float(s.get('near_plane', .1)),
              luminance_epsilon=float(s['luminance_epsilon']), tile_size=int(s.get('tile_size', 8)), time_range=(start, end))
    if 'compile_projection' in s:
        kw['compile_projection'] = bool(s['compile_projection'])
    return SceneTangentRenderSession(scene, **kw)
