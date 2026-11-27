"""Time-model utilities for adaptive temporal event integration."""

from evroot.time_models.hermite import (
    hermite_eval,
    hermite_eval_derivative,
    solve_hermite_interval,
)
from evroot.time_models.adaptive import AdaptiveConfig, adaptive_hermite_simulate
from evroot.time_models.error_features import compute_interval_error_features

__all__ = [
    "hermite_eval",
    "hermite_eval_derivative",
    "solve_hermite_interval",
    "AdaptiveConfig",
    "adaptive_hermite_simulate",
    "compute_interval_error_features",
]
