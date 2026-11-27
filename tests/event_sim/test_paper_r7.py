"""Round-7 additions: fast matcher, TIDES gate/catch-up variants, aggregation names."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def test_fast_matcher_equals_maximum_v2():
    from evroot.evaluation.event_matching import match_events
    from evroot.evaluation.fast_matching import match_count, polarity_flip_fraction
    rng = np.random.default_rng(0)
    for _ in range(60):
        n, m = rng.integers(0, 60, 2)
        P = dict(x=rng.integers(0, 3, n), y=rng.integers(0, 2, n), t=np.sort(rng.uniform(0, 1, n)), p=rng.choice([-1, 1], n))
        R = dict(x=rng.integers(0, 3, m), y=rng.integers(0, 2, m), t=np.sort(rng.uniform(0, 1, m)), p=rng.choice([-1, 1], m))
        tol = float(rng.uniform(.01, .2))
        assert match_count(P, R, tol) == match_events(P, R, time_tolerance=tol, protocol='maximum_v2')['n_matched']
    ev = dict(x=np.zeros(4, int), y=np.zeros(4, int), t=np.array([0, 1e-3, 2e-3, 10e-3]), p=np.array([1, -1, -1, 1]))
    assert polarity_flip_fraction(ev) == pytest.approx(1 / 3)


def _tides():
    from experiments.scripts.paper_r6.tides_bridge import tides_settings
    root, _, _ = tides_settings()
    if not (root / 'tides_sim').is_dir():
        pytest.skip(f'TIDES folder not found at {root}')
    sys.path.insert(0, str(root))
    import tides_sim
    return tides_sim


def test_tides_gate_either_and_catch_up():
    ts = _tides()
    def render(t):      # an opaque surface enters an empty pixel at t = 2.5 ms: L jumps by 0.35, slope 0 afterwards
        on = t >= 2.5e-3
        return SimpleNamespace(log_luminance=torch.full((1, 1), 0.35 if on else 0.0, dtype=torch.float64),
                               dlog_luminance_dt=torch.zeros(1, 1, dtype=torch.float64),
                               alpha=torch.full((1, 1), 1.0 if on else 0.0), dalpha_dt=torch.zeros(1, 1),
                               contributor_count=torch.ones(1, 1))
    base = dict(contrast_positive=.1, contrast_negative=.1, base_dt=1e-3)
    n = lambda **k: len(ts.simulate_tides(render, start=0., end=6e-3, cfg=ts.TidesConfig(**base, **k))[2])
    assert n() == 0                                  # linear model + start gate: the entering surface is lost
    assert n(gate_mode='either') == 0                # linear prediction with zero slope still misses it
    assert n(gate_mode='either', catch_up=True) == 3 # crossings revealed by the next render: 0.1, 0.2, 0.3
    assert n(b_min=0.0, catch_up=True) == 3
    _, _, t, p, _ = ts.simulate_tides(render, start=0., end=6e-3, cfg=ts.TidesConfig(**base, gate_mode='either', catch_up=True))
    assert (p > 0).all() and ((t >= 2e-3) & (t <= 3e-3)).all()


def test_variant_names_and_protocols():
    from experiments.scripts.paper_r6.tides_bridge import parse_variant, is_tides
    from experiments.scripts.aggregate_m3ed_r5 import protocol_of
    assert parse_variant('tidesb_250') == dict(model='linear', schedule='fixed', base_dt=1 / 250, gate_mode='either')
    assert parse_variant('tidesadaptbc_250')['catch_up'] is True and parse_variant('tidesadaptbc_250')['schedule'] == 'adaptive'
    assert parse_variant('tidesn_250')['b_min'] == 0.0 and 'gate_mode' not in parse_variant('tidesn_250')
    assert parse_variant('tidesnc_250')['catch_up'] is True and parse_variant('tidesqn_250')['b_min'] == 0.0
    assert parse_variant('tidesqb_16000')['model'] == 'quadratic'
    with pytest.raises(ValueError):
        parse_variant('tidesqbc_250')
    assert is_tides('tidesbc_16000') and not is_tides('tidesx_16000') and not is_tides('rgb_float')
    assert protocol_of('street_event_gs_tol250') is None and protocol_of('tidesadaptbc_250') is None
    assert protocol_of('rgb_float@tides10x') == 'tides10x'
