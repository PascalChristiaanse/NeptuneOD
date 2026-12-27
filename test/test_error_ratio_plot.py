"""Tests for the ``TrueToFormalErrorRatio`` array plotter."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from orbitdet.visualization import (  # noqa: E402
    TrueToFormalErrorRatio,
    TrueToFormalErrorRatioComparison,
)
from orbitdet.visualization.error_ratio import _safe_ratio  # noqa: E402


def _arrays(n=20):
    """A true error that is exactly twice the formal error."""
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
    def test_three_panels(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatio(_cfg(), epochs, components, sigma)
        fig, axes = plot._make_figure()
        assert len(axes) == 3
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
                titles={"r": "Radial", "s": "Along", "w": "Cross"},
                axes={"x_label": "Time", "y_label": "Ratio"},
            ),
            epochs,
            components,
            sigma,
        )
        fig, axes = plot._make_figure()
        assert [ax.get_title() for ax in axes] == ["Radial", "Along", "Cross"]
        assert axes[0].get_ylabel() == "Ratio"
        assert axes[2].get_xlabel() == "Time"
        plt.close(fig)


class TestTrueToFormalErrorRatioComparison:
    def test_three_panels_overlay_one_curve_per_fit(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatioComparison(
            _cfg(),
            [epochs, epochs[::2]],
            [components, components[::2]],
            [sigma, sigma[::2]],
            ["a", "b"],
        )
        fig, axes = plot._make_figure()

        assert len(axes) == 3
        # Two data curves per panel, plus the signed reference lines.
        curves = [
            [line for line in ax.lines if line.get_label() in ("a", "b")] for ax in axes
        ]
        assert [len(panel) for panel in curves] == [2, 2, 2]
        assert axes[0].get_shared_x_axes().joined(axes[0], axes[2])
        assert [line.get_label() for line in curves[0]] == ["a", "b"]
        plt.close(fig)

    def test_each_curve_is_its_own_true_over_formal_ratio(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatioComparison(
            _cfg(),
            [epochs, epochs],
            [components, components * 3.0],
            [sigma, sigma],
            ["one", "three"],
        )
        fig, axes = plot._make_figure()

        assert np.allclose(axes[0].lines[0].get_ydata(), 2.0)
        assert np.allclose(axes[0].lines[1].get_ydata(), 6.0)
        plt.close(fig)

    def test_absolute_mode_and_reference_line(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatioComparison(
            _cfg(styling={"absolute": True}),
            [epochs, epochs],
            [-components, components],
            [sigma, sigma],
            ["neg", "pos"],
        )
        fig, axes = plot._make_figure()

        assert np.allclose(axes[0].lines[0].get_ydata(), 2.0)
        assert np.allclose(axes[0].lines[1].get_ydata(), 2.0)
        # One reference line per panel for an absolute ratio.
        assert [line.get_ydata()[0] for line in axes[0].lines[2:]] == [1.0]
        plt.close(fig)

    def test_envelope_is_applied_per_series(self):
        epochs, components, sigma = _arrays(n=100)
        plot = TrueToFormalErrorRatioComparison(
            _cfg(styling={"absolute": True, "envelope_days": 10.0}),
            [epochs, epochs],
            [components, components],
            [sigma, sigma],
            ["a", "b"],
        )
        fig, axes = plot._make_figure()

        # 100 samples over 365 days in 10-day windows -> ~37 points, not 100.
        assert 30 <= len(axes[0].lines[0].get_ydata()) <= 40
        plt.close(fig)

    def test_bottom_legend_is_drawn_once(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatioComparison(
            _cfg(legend={"position": "bottom", "ncols": 2}),
            [epochs, epochs],
            [components, components],
            [sigma, sigma],
            ["first", "second"],
        )
        fig, _ = plot._make_figure()

        assert len(fig.legends) == 1
        assert [text.get_text() for text in fig.legends[0].get_texts()] == [
            "first",
            "second",
        ]
        plt.close(fig)

    def test_default_labels_and_validation(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatioComparison(
            _cfg(), [epochs, epochs], [components, components], [sigma, sigma]
        )
        fig, axes = plot._make_figure()
        labels = [
            line.get_label()
            for line in axes[0].lines
            if not line.get_label().startswith("_")
        ]
        assert labels == ["Result 0", "Result 1"]
        plt.close(fig)

        with pytest.raises(ValueError, match="non-empty"):
            TrueToFormalErrorRatioComparison(_cfg(), [], [], [])
        with pytest.raises(ValueError, match="one of"):
            TrueToFormalErrorRatioComparison(_cfg(), [epochs], [components], [])
        with pytest.raises(ValueError, match="labels has"):
            TrueToFormalErrorRatioComparison(
                _cfg(), [epochs, epochs], [components, components], [sigma, sigma], ["one"]
            )

    def test_mismatched_shapes_raise(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatioComparison(
            _cfg(), [epochs], [components], [sigma[:, :2]]
        )
        with pytest.raises(ValueError, match="same shape"):
            plot._make_figure()

    def test_log_scale_requires_absolute(self):
        epochs, components, sigma = _arrays()
        plot = TrueToFormalErrorRatioComparison(
            _cfg(styling={"log_scale": True}),
            [epochs],
            [components],
            [sigma],
        )
        with pytest.raises(ValueError, match="requires styling.absolute"):
            plot._make_figure()
