"""Explicit transmittance truncation settings shared by scalar and RGB paths."""
from __future__ import annotations
import math
import os


def transmittance_settings():
    policy = os.environ.get('EVENTGS_TRANSMITTANCE_POLICY', 'stock')
    if policy not in {'stock', 'smooth', 'full'}:
        raise ValueError(f'Invalid transmittance_policy: {policy}')
    epsilon = float(os.environ.get('EVENTGS_TRANSMITTANCE_EPS', '1e-5'))
    if not math.isfinite(epsilon) or not 0 < epsilon < .1:
        raise ValueError('transmittance_epsilon must be finite and in (0, .1)')
    return {'stock': 0, 'smooth': 1, 'full': 2}[policy], epsilon
