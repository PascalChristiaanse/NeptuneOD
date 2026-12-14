"""Tests for the moving-window envelope support in the RSW plotters."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from orbitdet.visualization.RSW_distance import (  # noqa: E402
    DEFAULT_ENVELOPE_MODE,
    ENVELOPE_MODES,
    _datetimes_to_seconds_since_j2000,
    _seconds_since_j2000_to_datetimes,
    envelope_mode,
    envelope_series,
    plot_envelope,
    zorder_for_width,
)


def _cfg(**styling):
    return OmegaConf.create({"styling": styling})


# -- datetime round trip ----------------------------------------------------


def test_datetime_conversion_round_trips():
    epochs = np.array([0.0, 86400.0, 1.0e9])
    times = _seconds_since_j2000_to_datetimes(epochs)
    np.testing.assert_allclose(_datetimes_to_seconds_since_j2000(times), epochs)


def test_datetime_conversion_is_resolution_independent():
    """A nanosecond-resolution index must not be read as nanoseconds."""
    times = _seconds_since_j2000_to_datetimes(np.array([0.0, 86400.0]))
    # Force the older pandas resolution explicitly.
    times = times.astype("datetime64[ns]")
    np.testing.assert_allclose(_datetimes_to_seconds_since_j2000(times), [0.0, 86400.0])


# -- envelope_mode ----------------------------------------------------------


def test_no_window_means_no_mode():
    assert envelope_mode(_cfg()) is None


def test_default_mode_is_max():
    assert DEFAULT_ENVELOPE_MODE == "max"
    assert envelope_mode(_cfg(envelope_days=30.0)) == "max"


def test_minmax_mode_is_accepted():
    assert envelope_mode(_cfg(envelope_days=30.0, envelope_mode="minmax")) == "minmax"


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="Unknown envelope mode 'band'"):
        envelope_mode(_cfg(envelope_days=30.0, envelope_mode="band"))


def test_supported_modes():
    assert set(ENVELOPE_MODES) == {"max", "minmax"}


# -- envelope_series --------------------------------------------------------


def _oscillation(n=20000, days=100.0, period_days=5.877, amplitude=100.0):
    epochs = np.linspace(0.0, days * 86400.0, n)
    values = amplitude * np.sin(2.0 * np.pi * epochs / (period_days * 86400.0))
    return epochs, values


def test_no_window_passes_the_series_through():
    epochs, values = _oscillation()
    centres, low, high, mode = envelope_series(_cfg(), epochs, values)
    assert mode is None
    assert low is None
    np.testing.assert_array_equal(centres, epochs)
    np.testing.assert_array_equal(high, values)


def test_max_mode_returns_only_the_upper_edge():
    epochs, values = _oscillation()
    centres, low, high, mode = envelope_series(_cfg(envelope_days=30.0), epochs, values)
    assert mode == "max"
    assert low is None
    assert len(centres) < len(epochs)
    assert np.nanmax(high) == pytest.approx(100.0, abs=1e-3)


def test_minmax_mode_returns_both_edges():
    epochs, values = _oscillation()
    centres, low, high, mode = envelope_series(
        _cfg(envelope_days=30.0, envelope_mode="minmax"), epochs, values
    )
    assert mode == "minmax"
    assert low is not None
    assert np.nanmin(low) == pytest.approx(-100.0, abs=1e-3)
    assert np.nanmax(high) == pytest.approx(100.0, abs=1e-3)


def test_envelope_reduces_the_point_count():
    epochs, values = _oscillation()
    centres, _, _, _ = envelope_series(_cfg(envelope_days=30.0), epochs, values)
    # 100 days in 30-day windows -> 4 points, not 20000.
    assert len(centres) == 4


# -- plot_envelope ----------------------------------------------------------


def test_plain_mode_draws_one_line():
    epochs, values = _oscillation(n=100)
    fig, ax = plt.subplots()
    plot_envelope(ax, epochs, None, values, None, color="C0", label="series")
    assert len(ax.lines) == 1
    assert len(ax.collections) == 0
    assert ax.lines[0].get_label() == "series"
    plt.close(fig)


def test_max_mode_draws_one_line():
    epochs, values = _oscillation(n=100)
    fig, ax = plt.subplots()
    plot_envelope(ax, epochs, None, values, "max", color="C0", label="series")
    assert len(ax.lines) == 1
    assert len(ax.collections) == 0
    assert ax.lines[0].get_label() == "series"
    plt.close(fig)


def test_minmax_mode_draws_a_band_and_two_edges():
    epochs, values = _oscillation(n=100)
    fig, ax = plt.subplots()
    plot_envelope(ax, epochs, -values, values, "minmax", color="C0", label="series")
    assert len(ax.lines) == 2
    assert len(ax.collections) == 1
    # Only the upper edge carries the label, so the legend has one entry.
    assert [line.get_label() for line in ax.lines] == ["_child1", "series"]
    plt.close(fig)


def test_band_alpha_is_honoured():
    epochs, values = _oscillation(n=100)
    fig, ax = plt.subplots()
    plot_envelope(ax, epochs, -values, values, "minmax", color="C0", band_alpha=0.5)
    assert ax.collections[0].get_alpha() == pytest.approx(0.5)
    plt.close(fig)


# -- line styles ------------------------------------------------------------


def test_plain_mode_forwards_the_linestyle():
    epochs, values = _oscillation(n=100)
    fig, ax = plt.subplots()
    plot_envelope(ax, epochs, None, values, None, color="C0", linestyle="--")
    assert ax.lines[0].get_linestyle() == "--"
    plt.close(fig)


def test_max_mode_forwards_the_linestyle():
    epochs, values = _oscillation(n=100)
    fig, ax = plt.subplots()
    plot_envelope(ax, epochs, None, values, "max", color="C0", linestyle=":")
    assert ax.lines[0].get_linestyle() == ":"
    plt.close(fig)


def test_minmax_mode_forwards_the_linestyle_to_both_edges():
    epochs, values = _oscillation(n=100)
    fig, ax = plt.subplots()
    plot_envelope(ax, epochs, -values, values, "minmax", color="C0", linestyle="-.")
    assert [line.get_linestyle() for line in ax.lines] == ["-.", "-."]
    plt.close(fig)


def test_a_dash_pattern_is_accepted():
    epochs, values = _oscillation(n=100)
    fig, ax = plt.subplots()
    plot_envelope(ax, epochs, None, values, "max", color="C0", linestyle=(0.0, (7.0, 2.0)))
    assert ax.lines[0].get_linestyle() == "--"
    plt.close(fig)


# -- z-order ----------------------------------------------------------------


def test_zorder_is_forwarded_to_the_line():
    epochs, values = _oscillation(n=100)
    fig, ax = plt.subplots()
    plot_envelope(ax, epochs, None, values, "max", color="C0", zorder=3.5)
    assert ax.lines[0].get_zorder() == pytest.approx(3.5)
    plt.close(fig)


def test_minmax_band_sits_below_its_own_edges():
    epochs, values = _oscillation(n=100)
    fig, ax = plt.subplots()
    plot_envelope(ax, epochs, -values, values, "minmax", color="C0", zorder=3.0)
    assert ax.collections[0].get_zorder() == pytest.approx(2.5)
    assert all(line.get_zorder() == pytest.approx(3.0) for line in ax.lines)
    plt.close(fig)


def test_a_thin_line_drawn_last_covers_a_thick_one():
    """The whole point of the width channel: the thin line stays visible."""
    epochs, values = _oscillation(n=100)
    widths = [3.6, 0.9]
    fig, ax = plt.subplots()
    for index in range(2):
        plot_envelope(
            ax,
            epochs,
            None,
            values,
            "max",
            color=f"C{index}",
            linewidth=widths[index],
            zorder=zorder_for_width(widths, index),
        )
    thick, thin = ax.lines
    assert thin.get_zorder() > thick.get_zorder()
    plt.close(fig)
