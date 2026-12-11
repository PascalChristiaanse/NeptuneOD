"""Tests for the ``TrueToFormalErrorRatio`` array plotter."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from orbitdet.visualization import TrueToFormalErrorRatio  # noqa: E402
from orbitdet.visualization.error_ratio import _safe_ratio  # noqa: E402


def _arrays(n=20):
    """A true error that is exactly twice the formal error, plus a norm case."""
    epochs = np.linspace(0.0, 86400.0 * 365.0, n)
    sigma = np.column_stack(
        [
            np.full(n, 10.0),
            np.full(n, 20.0),
            np.full(n, 40.0),
        ]
    )
    components = 2.0 * sigma
    return epochs, components, sigma


def _cfg(**ratio_cfg):
    return OmegaConf.create(ratio_cfg)


class TestSafeRatio:
    def test_divides_where_the_denominator_is_positive(self):
        ratio = _safe_ratio(np.array([2.0, -4.0]), np.array([1.0, 2.0]))
        assert ratio == pytest.approx([2.0, -2.0])

    def test_zero_denominator_is_nan_not_inf(self):
        ratio = _safe_ratio(np.array([1.0, 1.0]), np.array([0.0, 2.0]))
        assert np.isnan(ratio[0])
        assert ratio[1] == pytest.approx(0.5)

    def test_non_finite_inputs_are_nan(self):
        ratio = _safe_ratio(np.array([np.nan, 1.0]), np.array([1.0, np.inf]))
        assert np.isnan(ratio).all()


class TestTrueToFormalErrorRatio:
    def test_four_panels(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(_cfg(), epochs, components, sigma)
        fig, axes = plot._make_figure()
        assert len(axes) == 4
        plt.close(fig)

    def test_ratio_is_true_over_formal(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(_cfg(), epochs, components, sigma)
        fig, axes = plot._make_figure()
        # The true error is twice the formal error in every component.
        for ax in axes:
            y = ax.lines[0].get_ydata()
            assert np.allclose(y, 2.0)
        plt.close(fig)

    def test_norm_panel_uses_quadrature_sigma(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(_cfg(), epochs, components, sigma)
        fig, axes = plot._make_figure()
        # |2*sigma| / sqrt(sum(sigma**2)) == 2 for a uniform scale factor.
        y = axes[3].lines[0].get_ydata()
        assert np.allclose(y, 2.0)
        plt.close(fig)

    def test_reference_line_at_one(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(_cfg(), epochs, components, sigma)
        fig, axes = plot._make_figure()
        # One reference line per panel for a signed ratio: +1 and -1.
        levels = [line.get_ydata()[0] for line in axes[0].lines[1:]]
        assert 1.0 in levels
        assert -1.0 in levels
        plt.close(fig)

    def test_absolute_mode_drops_the_negative_reference(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(_cfg(styling={"absolute": True}), epochs, components, sigma)
        fig, axes = plot._make_figure()
        levels = [line.get_ydata()[0] for line in axes[0].lines[1:]]
        assert levels == [1.0]
        plt.close(fig)

    def test_absolute_mode_makes_the_ratio_positive(self):
        epochs, components, sigma = _arrays()
        components = -components
        plot = TrueToFormalErrorRatio(_cfg(styling={"absolute": True}), epochs, components, sigma)
        fig, axes = plot._make_figure()
        assert np.allclose(axes[0].lines[0].get_ydata(), 2.0)
        plt.close(fig)

    def test_signed_mode_keeps_the_sign(self):
        epochs, components, sigma = _arrays()
        components = -components
        plot = TrueToFormalErrorRatio(_cfg(), epochs, components, sigma)
        fig, axes = plot._make_figure()
        assert np.allclose(axes[0].lines[0].get_ydata(), -2.0)
        plt.close(fig)

    def test_zero_formal_error_becomes_a_gap(self):
        epochs, components, sigma = _arrays()
        sigma[5, 0] = 0.0
        plot = TrueToFormalErrorRatio(_cfg(), epochs, components, sigma)
        fig, axes = plot._make_figure()
        y = axes[0].lines[0].get_ydata()
        assert np.isnan(y[5])
        assert np.isfinite(y[4])
        plt.close(fig)

    def test_mismatched_shapes_raise(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(_cfg(), epochs, components, sigma[:, :2])
        with pytest.raises(ValueError, match="same shape"):
            plot._make_figure()

    def test_too_few_components_raise(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(_cfg(), epochs, components[:, :2], sigma[:, :2])
        with pytest.raises(ValueError, match=r"\(N, >=3\)"):
            plot._make_figure()

    def test_envelope_reduces_to_window_extrema(self):
        epochs, components, sigma = _arrays(n=100)
        plot = TrueToFormalErrorRatio(
            _cfg(styling={"envelope_days": 10.0}), epochs, components, sigma
        )
        fig, axes = plot._make_figure()
        # 100 samples over 365 days in 10-day windows -> ~37 points, not 100.
        y = axes[0].lines[0].get_ydata()
        assert 30 <= len(y) <= 40
        plt.close(fig)

    def test_envelope_keeps_the_peak(self):
        """The envelope must not smooth away the maximum it exists to show."""
        epochs, components, sigma = _arrays(n=100)
        components[50, 0] = 10.0 * sigma[50, 0]
        plot = TrueToFormalErrorRatio(
            _cfg(styling={"absolute": True, "envelope_days": 10.0}), epochs, components, sigma
        )
        fig, axes = plot._make_figure()
        assert np.nanmax(axes[0].lines[0].get_ydata()) == pytest.approx(10.0)
        plt.close(fig)

    def test_envelope_rejects_a_non_positive_window(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(
            _cfg(styling={"envelope_days": 0.0}), epochs, components, sigma
        )
        with pytest.raises(ValueError, match="must be positive"):
            plot._make_figure()

    def test_log_scale_requires_absolute(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(_cfg(styling={"log_scale": True}), epochs, components, sigma)
        with pytest.raises(ValueError, match="requires styling.absolute"):
            plot._make_figure()

    def test_log_scale_sets_a_log_y_axis(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(
            _cfg(styling={"absolute": True, "log_scale": True}), epochs, components, sigma
        )
        fig, axes = plot._make_figure()
        assert axes[0].get_yscale() == "log"
        plt.close(fig)

    def test_labels_come_from_the_config(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(
            _cfg(
                titles={"r": "Radial", "s": "Along", "w": "Cross", "norm": "Norm"},
                axes={"x_label": "Time", "y_label": "Ratio"},
            ),
            epochs,
            components,
            sigma,
        )
        fig, axes = plot._make_figure()
        assert [ax.get_title() for ax in axes] == ["Radial", "Along", "Cross", "Norm"]
        assert axes[0].get_ylabel() == "Ratio"
        assert axes[2].get_xlabel() == "Time"
        plt.close(fig)
