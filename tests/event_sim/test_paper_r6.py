"""Round-6 additions: TIDES re-implementation, window registry, robust timing metrics,
motion scale, flow ground truth, aggregation protocol tables, flow simulator list."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------- TIDES ----
def _tides():
    from experiments.scripts.paper_r6.tides_bridge import tides_settings
    root, _, _ = tides_settings()
    if not (root / 'tides_sim').is_dir():
        pytest.skip(f'TIDES folder not found at {root}')
    sys.path.insert(0, str(root))
    import tides_sim
    return tides_sim


def _render(fn, dfn, H=2, W=3):
    def r(t):
        L = fn(t) * torch.ones(H, W, dtype=torch.float64); D = dfn(t) * torch.ones(H, W, dtype=torch.float64)
        return SimpleNamespace(log_luminance=L, dlog_luminance_dt=D, alpha=torch.ones(H, W),
                               dalpha_dt=torch.zeros(H, W), contributor_count=torch.ones(H, W))
    return r


def test_tides_linear_exact_on_linear_signal():
    ts = _tides()
    cfg = ts.TidesConfig(contrast_positive=.1, contrast_negative=.1, base_dt=1e-3)
    x, y, t, p, d = ts.simulate_tides(_render(lambda t: 2.0 * t, lambda t: 2.0), start=0., end=0.21, cfg=cfg)
    per_pixel = t[(x == 0) & (y == 0)].numpy()
    assert np.allclose(per_pixel, 0.05 * np.arange(1, 5), atol=1e-12)       # crossings of 0.1, 0.2, ... at 2/s
    assert (p > 0).all() and d["queries"] == 211


def test_tides_no_degenerate_trailing_step():
    ts = _tides()
    cfg = ts.TidesConfig(contrast_positive=.1, contrast_negative=.1, base_dt=1 / 250)
    *_, d = ts.simulate_tides(_render(lambda t: 0.0, lambda t: 0.0), start=78.267143, end=78.327143, cfg=cfg)
    assert d['steps'] == 15 and d['queries'] == 16 and d['min_dt'] > 1e-3


def test_tides_quadratic_exact_on_quadratic_signal_and_gate():
    ts = _tides()
    cfg = ts.TidesConfig(contrast_positive=.1, contrast_negative=.1, base_dt=5e-3, model='quadratic')
    x, y, t, p, _ = ts.simulate_tides(_render(lambda t: 10 * t * t, lambda t: 20 * t), start=0., end=0.305, cfg=cfg)
    k = np.arange(1, 10); expect = np.sqrt(0.1 * k / 10)
    assert np.allclose(t[(x == 0) & (y == 0)].numpy(), expect, atol=1e-9)
    gated = _render(lambda t: 2.0 * t, lambda t: 2.0)
    def r(tq):
        o = gated(tq); o.alpha = torch.zeros_like(o.alpha); return o
    _, _, t2, _, _ = ts.simulate_tides(r, start=0., end=.2, cfg=ts.TidesConfig(contrast_positive=.1, contrast_negative=.1))
    assert len(t2) == 0


def test_tides_variant_parsing():
    from experiments.scripts.paper_r6.tides_bridge import parse_variant, is_tides
    assert parse_variant('tides_250') == dict(model='linear', schedule='fixed', base_dt=1 / 250)
    assert parse_variant('tidesq_16000')['model'] == 'quadratic'
    assert parse_variant('tidesadapt_250')['schedule'] == 'adaptive'
    assert is_tides('tidesadapt_8000') and not is_tides('rgb_float')


# ------------------------------------------------------- window registry ----
def test_window_registry_guards(tmp_path, monkeypatch):
    from evroot.io import m3ed_windows as mw
    man = tmp_path / 'manifest.json'
    man.write_text(json.dumps(dict(origin_us=0, windows=[dict(id='w0', start_s=1.0, end_s=1.05)])))
    monkeypatch.setattr(mw, 'manifest_path', lambda s: man)
    reg = tmp_path / 'reg.json'
    reg.write_text(json.dumps({'s': [dict(id='w0', start_s=1.0, end_s=1.05), dict(id='e1', start_s=2.0, end_s=2.05)]}))
    monkeypatch.setenv('EVENTGS_M3ED_WINDOW_REGISTRY', str(reg))
    assert [w['id'] for w in mw.load_manifest('s')['windows']] == ['w0', 'e1']
    reg.write_text(json.dumps({'s': [dict(id='w0', start_s=1.01, end_s=1.06)]}))
    with pytest.raises(ValueError):
        mw.load_manifest('s')
    reg.write_text(json.dumps({'s': [dict(id='e1', start_s=2.0, end_s=2.05)]}))
    with pytest.raises(ValueError):
        mw.load_manifest('s')
    monkeypatch.delenv('EVENTGS_M3ED_WINDOW_REGISTRY')
    assert [w['id'] for w in mw.load_manifest('s')['windows']] == ['w0']


# ------------------------------------------------------- timing metrics ----
def test_robust_ignll_bounded_and_w1():
    from evroot.evaluation.timing_structure import (robust_inverse_gaussian_nll, inverse_gaussian_nll, log_isi_w1,
                                                     ROBUST_NLL_CLIP)
    rng = np.random.default_rng(0)
    real = 1e-4 + rng.exponential(5e-3, 5000)        # all ISIs above the 10 us floor
    frame = np.full(5000, 1e-3)                       # degenerate frame-quantised model
    r = robust_inverse_gaussian_nll(real, frame)
    assert np.isfinite(r) and r <= ROBUST_NLL_CLIP
    assert inverse_gaussian_nll(real, frame) > r      # the legacy version blows up
    assert log_isi_w1(real, real) == 0
    assert log_isi_w1(real, real * 10) == pytest.approx(1.0, abs=1e-9)


def test_motion_scale_and_motion_chamfer():
    from evroot.evaluation.timing_structure import motion_scale, timing_structure
    H, W, v = 32, 64, 120.0
    xs = torch.arange(W, dtype=torch.float64)[None].expand(H, W)
    L = torch.sin(xs / 5.0); D = -v * torch.cos(xs / 5.0) / 5.0          # L(x - v t) at t = 0
    assert motion_scale(L, D) == pytest.approx(v, rel=1e-2)
    ev = dict(x=np.array([1, 2]), y=np.array([1, 1]), t=np.array([0.01, 0.02]), p=np.array([1, 1]))
    ts = timing_structure(ev, ev, width=W, height=H, start=0., end=.05, motion_px_per_s=v)
    assert ts['chamfer_motion'] == 0 and ts['motion_px_per_s'] == v
    assert math.isnan(timing_structure(ev, ev, width=W, height=H, start=0., end=.05)['chamfer_motion'])


# --------------------------------------------------------------- flow GT ----
def test_flow_from_depth_translation_and_identity():
    from evroot.sim2real.flow import flow_from_depth
    K = torch.tensor([[500., 0, 640], [0, 500., 360], [0, 0, 1]])
    I = torch.eye(4); depth = torch.full((4, 6), 10.0); depth[0, 0] = 0
    f, v = flow_from_depth(depth, I, I, K, (100, 200, 6, 4))
    assert torch.allclose(f, torch.zeros_like(f)) and not v[0, 0] and v.sum() == 23
    B = torch.eye(4); B[0, 3] = -0.2                  # camera moves +0.2 m in x -> points move -x by 0.2 m
    f, v = flow_from_depth(depth, I, B, K, (100, 200, 6, 4))
    assert torch.allclose(f[0][v], torch.full_like(f[0][v], -500 * 0.2 / 10), atol=1e-4)
    assert torch.allclose(f[1][v], torch.zeros_like(f[1][v]), atol=1e-5)


def test_flow_net_and_metrics():
    from evroot.sim2real.flow import FlowUNet, flow_metrics, epe_loss
    net = FlowUNet(10, 8)
    out = net(torch.zeros(2, 10, 20, 30))
    assert out.shape == (2, 2, 20, 30) and float(out.abs().max()) == 0
    g = torch.zeros(1, 2, 4, 4); g[:, 0] = 4.0; m = torch.ones(1, 4, 4, dtype=torch.bool)
    r = flow_metrics(torch.zeros_like(g), g, m)
    assert r['epe'] == 4 and r['px3'] == 1 and r['outlier'] == 1 and r['gt_mag'] == 4
    assert float(epe_loss(g, g, m)) == 0


def test_flow_simulator_list():
    import yaml
    from experiments.scripts.sim2real_flow import simulators
    cfg = yaml.safe_load((ROOT / 'experiments/configs/paper_r6/sim2real_flow.yaml').read_text())
    s = simulators(cfg)
    for name in ('street_event_gs', 'rgb_float@tides10x', 'v2ehdr_float', 'v2ehdr_float@native', 'dvs_voltmeter',
                 'dvs_voltmeter@tides10x', 'tides_250', 'tidesadapt_250', 'control_zero', 'real_events_reference'):
        assert name in s
    assert len(s) == len(set(s))


# ------------------------------------------------------------ aggregation ----
def test_protocol_of():
    from experiments.scripts.aggregate_m3ed_r5 import protocol_of
    assert protocol_of('street_event_gs') is None and protocol_of('tidesq_250') is None
    assert protocol_of('rgb_float') == 'dense' and protocol_of('v2ehdr_float@tides10x') == 'tides10x'
    assert protocol_of('dvs_voltmeter@tides10x') == 'tides10x'
