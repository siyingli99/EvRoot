"""r5c: explicit rule at the event-time resolution floor; invalid M3ED IMU packets."""
import numpy as np
import pytest
import torch

from evroot.renderer.render_types import TangentRenderOutput
from evroot.sensor.event_state import EventState
from evroot.time_models.event_time import EventTimeConfig, simulate_event_time
from evroot.time_models.hermite import hermite_eval, hermite_eval_derivative

H = 1.220703125e-7


def _renderer(device):
    """Grazing pixel whose coarse/fine embedded solutions disagree even in FP64
    (same construction as test_precision_fallback, precise renders unchanged)."""
    values = (-1.2607169151306152, -1.2607171535491943, -1.260720133781433)
    derivatives = (.4606633484363556, .4607526659965515, .45974576473236084)

    class Renderer:
        def __call__(self, t, *, tile_ids=None):
            half = int(t >= H / 2); s = (t - half * H / 2) / (H / 2)
            args = [torch.tensor([[v]], device=device, dtype=torch.float64) for v in
                    (values[half], derivatives[half], values[half + 1], derivatives[half + 1])]
            L = hermite_eval(s, *args, H / 2); D = hermite_eval_derivative(s, *args, H / 2) / (H / 2)
            z = torch.zeros_like(L)
            return TangentRenderOutput(L, D, z, z, z.int(), dominant_contributor=z.int(), visibility_signature=z.int())

        def render_precise(self, t, *, tile_ids=None):
            return self(t, tile_ids=tile_ids)
    return Renderer()


def _state(device):
    R = torch.tensor([[-1.4607155323028564]], device=device, dtype=torch.float64)
    return EventState(R.clone(), torch.zeros_like(R), True)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('integrated', ['0', '1'])
def test_floor_rule(monkeypatch, device, integrated):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('CUDA required')
    monkeypatch.setenv('EVENTGS_GPU_INTERVAL_CONTROL', integrated)
    r = _renderer(device)
    base = dict(base_dt=H, min_dt=H, zero_event_guard=True, precision_fallback=True)
    with pytest.raises(RuntimeError, match='quality unresolved'):          # legacy default
        simulate_event_time(r, start_time=0, end_time=H, cfg=EventTimeConfig(**base), initial_state=_state(device))
    cfg = EventTimeConfig(**base, floor_policy='record_and_continue')
    events, state, diag = simulate_event_time(r, start_time=0, end_time=H, cfg=cfg, initial_state=_state(device))
    assert diag.n_floor_accepted_pixels == 1 and diag.n_quality_unresolved_pixels == 0
    rec = diag.floor_accepted[0]
    assert rec['pixel'] == 0 and rec['t0'] == 0 and abs(rec['t1'] - H) < 1e-18 and rec['width_s'] <= cfg.min_dt * 1.01
    assert torch.all((events.t >= 0) & (events.t <= H))                       # any accepted event lies inside the floor interval
    # cap: a systematic failure is never absorbed
    with pytest.raises(RuntimeError, match='quality unresolved'):
        simulate_event_time(r, start_time=0, end_time=H, initial_state=_state(device),
                            cfg=EventTimeConfig(**base, floor_policy='record_and_continue', max_floor_accepted_pixels=0))
    # without the FP64 retry the floor rule does not apply
    with pytest.raises(RuntimeError, match='quality unresolved'):
        simulate_event_time(r, start_time=0, end_time=H, initial_state=_state(device),
                            cfg=EventTimeConfig(**{**base, 'precision_fallback': False}, floor_policy='record_and_continue'))


def test_floor_rule_not_used_above_floor():
    # depth limit with h > min_dt still raises under record_and_continue
    def sig(t, *, tile_ids=None):
        L = torch.full((1, 1), .4 * (t / .001) ** 5, dtype=torch.float64)
        D = torch.full((1, 1), 2000 * (t / .001) ** 4, dtype=torch.float64)
        z = torch.zeros_like(L); ids = torch.zeros_like(L, dtype=torch.int32)
        return TangentRenderOutput(L, D, z, z, ids, None, None, ids, ids)
    cfg = EventTimeConfig(base_dt=.001, min_dt=.0005, max_subdivision_depth=1, time_error_tolerance=1e-9,
                          visibility_bracket_dt=1e-9, floor_policy='record_and_continue')
    with pytest.raises(RuntimeError, match='quality unresolved'):
        simulate_event_time(sig, start_time=0, end_time=.001, cfg=cfg)


def test_invalid_floor_policy_rejected():
    with pytest.raises(ValueError):
        EventTimeConfig(floor_policy='ignore').validate()


def test_invalid_imu_packets_detected():
    from experiments.scripts.prepare_m3ed_imu import invalid_imu_packets
    ts = np.array([335000, 340000, np.iinfo(np.int64).min, 345000, 350000], dtype=np.int64)
    om = np.ones((5, 3)); om[2, 1] = np.nan
    bad = invalid_imu_packets(ts, om)
    assert bad.tolist() == [False, False, True, False, False]
    om2 = np.ones((5, 3)); om2[4, 0] = np.inf
    assert invalid_imu_packets(np.arange(5), om2).tolist() == [False] * 4 + [True]
