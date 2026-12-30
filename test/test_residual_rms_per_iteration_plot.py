"""Tests for the residual-RMS-per-iteration plot's y-axis scale.

The figure is how the convergence of a fit is read, so the axis scale is part of
the plot's meaning: on a linear axis every iteration after the first few
collapses onto the baseline.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from orbitdet.visualization import ResidualRMSPerIteration  # noqa: E402


class _FakeEstimationOutput:
    """Minimal stand-in carrying only the residual history the plotter reads."""

    def __init__(self, residual_history: np.ndarray):
        self.residual_history = residual_history


def _history(rms_per_iteration) -> np.ndarray:
    """One residual per iteration, so the RMS of an iteration is its value."""
    return np.asarray(rms_per_iteration, dtype=float).reshape(1, -1)


def _figure(scale: str | None, rms_per_iteration=(1e-3, 1e-5, 1e-7)):
    axes = {} if scale is None else {"axes": {"y_scale": scale}}
    cfg = OmegaConf.create({"plotter": "ResidualRMSPerIteration", **axes})
    plotter = ResidualRMSPerIteration(cfg, _FakeEstimationOutput(_history(rms_per_iteration)))
    fig, ax = plotter._make_figure()
    return fig, ax


def test_log_scale_is_applied_to_the_y_axis():
    fig, ax = _figure("log")
    try:
        assert ax.get_yscale() == "log"
    finally:
        plt.close(fig)


def test_linear_is_the_default():
    fig, ax = _figure(None)
    try:
        assert ax.get_yscale() == "linear"
    finally:
        plt.close(fig)


def test_unknown_scale_raises():
    with pytest.raises(ValueError, match="Unknown y_scale"):
        _figure("nonsense")


def test_log_scale_rejects_a_non_positive_rms():
    with pytest.raises(ValueError, match="strictly positive"):
        _figure("log", rms_per_iteration=(1e-3, 0.0, 1e-7))
