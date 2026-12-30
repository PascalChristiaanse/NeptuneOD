"""Tests for the shared moving-window extrema reduction."""

from __future__ import annotations

import numpy as np
import pytest
from omegaconf import OmegaConf

from orbitdet.visualization.envelope import (
    SECONDS_PER_DAY,
    envelope_window_seconds,
    moving_window_extrema,
    moving_window_max,
)


def _cfg(**styling):
    return OmegaConf.create({"styling": styling})


# -- moving_window_extrema --------------------------------------------------


def test_windows_tile_the_arc_from_the_first_epoch():
    """Window boundaries are relative to the first sample, not the calendar."""
    epochs = np.array([100.0, 150.0, 350.0, 450.0])
    centres, lows, highs = moving_window_extrema(epochs, [np.array([1.0, 2.0, 3.0, 4.0])], 200.0)

    # 100 and 150 fall in window 0; 350 and 450 in window 1.
    assert centres == pytest.approx([125.0, 400.0])
    assert lows[0] == pytest.approx([1.0, 3.0])
    assert highs[0] == pytest.approx([2.0, 4.0])


def test_extrema_are_per_series():
    epochs = np.array([0.0, 1.0, 2.0, 3.0])
    _, lows, highs = moving_window_extrema(
        epochs,
        [np.array([1.0, 5.0, 2.0, 3.0]), np.array([-1.0, -5.0, -2.0, -3.0])],
        2.0,
    )
    assert lows[0] == pytest.approx([1.0, 2.0])
    assert highs[0] == pytest.approx([5.0, 3.0])
    assert lows[1] == pytest.approx([-5.0, -3.0])
    assert highs[1] == pytest.approx([-1.0, -2.0])


def test_a_2d_array_is_one_series_per_column():
    epochs = np.array([0.0, 1.0, 2.0, 3.0])
    values = np.column_stack([np.array([1.0, 5.0, 2.0, 3.0]), np.array([0.0, 0.0, 9.0, 9.0])])
    _, lows, highs = moving_window_extrema(epochs, values, 2.0)
    assert len(lows) == 2
    assert highs[0] == pytest.approx([5.0, 3.0])
    assert highs[1] == pytest.approx([0.0, 9.0])


def test_nan_samples_are_ignored():
    epochs = np.array([0.0, 1.0, 2.0, 3.0])
    _, lows, highs = moving_window_extrema(epochs, [np.array([np.nan, 5.0, np.nan, 3.0])], 2.0)
    assert lows[0] == pytest.approx([5.0, 3.0])
    assert highs[0] == pytest.approx([5.0, 3.0])


def test_an_all_nan_window_yields_nan_not_zero():
    epochs = np.array([0.0, 1.0, 2.0, 3.0])
    _, lows, highs = moving_window_extrema(epochs, [np.array([np.nan, np.nan, 1.0, 2.0])], 2.0)
    assert np.isnan(lows[0][0])
    assert np.isnan(highs[0][0])
    assert highs[0][1] == pytest.approx(2.0)


def test_non_finite_epochs_are_dropped():
    epochs = np.array([0.0, np.nan, 1.0, 2.0])
    values = np.array([1.0, 99.0, 2.0, 3.0])
    centres, _, highs = moving_window_extrema(epochs, [values], 2.0)
    assert np.isfinite(centres).all()
    assert highs[0] == pytest.approx([2.0, 3.0])


def test_empty_input_returns_empty_output():
    centres, lows, highs = moving_window_extrema(np.empty(0), [np.empty(0)], 10.0)
    assert centres.size == 0
    assert lows[0].size == 0
    assert highs[0].size == 0


def test_non_positive_window_raises():
    with pytest.raises(ValueError, match="must be positive"):
        moving_window_extrema(np.array([0.0, 1.0]), [np.array([1.0, 2.0])], 0.0)


def test_mismatched_series_length_raises():
    with pytest.raises(ValueError, match="does not match epochs"):
        moving_window_extrema(np.array([0.0, 1.0, 2.0]), [np.array([1.0, 2.0])], 1.0)


def test_three_dimensional_series_raises():
    with pytest.raises(ValueError, match="1D or 2D"):
        moving_window_extrema(np.array([0.0, 1.0]), np.zeros((2, 2, 2)), 1.0)


def test_the_peak_of_a_fast_oscillation_survives():
    """The reduction exists to keep the peak, not to smooth it away."""
    epochs = np.linspace(0.0, 100.0 * SECONDS_PER_DAY, 20000)
    values = 100.0 * np.sin(2.0 * np.pi * epochs / (5.877 * SECONDS_PER_DAY))
    _, _, highs = moving_window_extrema(epochs, [values], 30.0 * SECONDS_PER_DAY)
    assert np.nanmax(highs[0]) == pytest.approx(100.0, abs=1e-3)


# -- moving_window_max ------------------------------------------------------


def test_moving_window_max_returns_only_the_upper_edge():
    epochs = np.array([0.0, 1.0, 2.0, 3.0])
    centres, highs = moving_window_max(epochs, [np.array([1.0, 5.0, 2.0, 3.0])], 2.0)
    assert centres == pytest.approx([0.5, 2.5])
    assert highs[0] == pytest.approx([5.0, 3.0])


# -- envelope_window_seconds ------------------------------------------------


def test_unset_window_returns_the_default():
    assert envelope_window_seconds(_cfg()) is None
    assert envelope_window_seconds(_cfg(), default=7.0) == 7.0


def test_window_is_converted_from_days_to_seconds():
    assert envelope_window_seconds(_cfg(envelope_days=2.0)) == pytest.approx(2.0 * SECONDS_PER_DAY)


def test_non_positive_configured_window_raises():
    with pytest.raises(ValueError, match="envelope_days must be positive"):
        envelope_window_seconds(_cfg(envelope_days=-1.0))
