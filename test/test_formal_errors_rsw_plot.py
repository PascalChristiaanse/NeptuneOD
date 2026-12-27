"""Tests for the ``PropagatedFormalErrorsRSW`` array plotter."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from orbitdet.visualization import (  # noqa: E402
    PropagatedFormalErrorsRSW,
    PropagatedFormalErrorsRSWComparison,
)
from orbitdet.visualization.base import PAPER_SIZES  # noqa: E402


def _arrays(n=20):
    epochs = np.linspace(0.0, 86400.0 * 365.0, n)
    errors = np.column_stack(
        [
            np.linspace(1.0, 2.0, n),
            np.linspace(10.0, 20.0, n),
            np.linspace(100.0, 200.0, n),
        ]
    )
    return epochs, errors


def _cfg(**cfg):
    return OmegaConf.create(cfg)


class TestPropagatedFormalErrorsRSW:
    def test_three_vertical_panels(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSW(_cfg(), epochs, errors)
        fig, axes = plot._make_figure()
        assert len(axes) == 3
        # Stacked vertically: each panel sits below the previous one.
        positions = [ax.get_position() for ax in axes]
        assert positions[0].y0 > positions[1].y0 > positions[2].y0
        plt.close(fig)

    def test_each_panel_plots_one_component(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSW(_cfg(), epochs, errors)
        fig, axes = plot._make_figure()
        for index, ax in enumerate(axes):
            y = ax.lines[0].get_ydata()
            assert np.allclose(y, errors[:, index])
        plt.close(fig)

    def test_panels_share_the_epoch_axis(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSW(_cfg(), epochs, errors)
        fig, axes = plot._make_figure()
        assert axes[0].get_shared_x_axes().joined(axes[0], axes[1])
        assert axes[1].get_shared_x_axes().joined(axes[1], axes[2])
        plt.close(fig)

    def test_only_the_bottom_panel_carries_the_x_label(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSW(
            _cfg(axes={"x_label": "Time"}), epochs, errors
        )
        fig, axes = plot._make_figure()
        assert axes[0].get_xlabel() == ""
        assert axes[1].get_xlabel() == ""
        assert axes[2].get_xlabel() == "Time"
        plt.close(fig)

    def test_panel_titles_come_from_the_config(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSW(
            _cfg(titles={"r": "Radial", "s": "Along", "w": "Cross"}),
            epochs,
            errors,
        )
        fig, axes = plot._make_figure()
        assert [ax.get_title() for ax in axes] == ["Radial", "Along", "Cross"]
        plt.close(fig)

    def test_suptitle_is_optional(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSW(_cfg(), epochs, errors)
        fig, _ = plot._make_figure()
        assert fig._suptitle is None
        plt.close(fig)

    def test_suptitle_is_drawn_when_configured(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSW(
            _cfg(titles={"suptitle": "Formal Errors"}), epochs, errors
        )
        fig, _ = plot._make_figure()
        assert fig._suptitle.get_text() == "Formal Errors"
        plt.close(fig)

    def test_observation_windows_are_drawn_on_every_panel(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSW(
            _cfg(), epochs, errors, observation_windows=[(0.0, 86400.0)]
        )
        fig, axes = plot._make_figure()
        for ax in axes:
            # One data line plus two window markers.
            assert len(ax.lines) == 3
        plt.close(fig)

    def test_quarter_corner_paper_size(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSW(
            _cfg(figure={"paper_size": "quarter_corner"}), epochs, errors
        )
        fig, _ = plot._make_figure()
        assert fig.get_size_inches().tolist() == list(PAPER_SIZES["quarter_corner"])
        plt.close(fig)

    def test_unit_conversion_applies_to_every_panel(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSW(
            _cfg(axes={"unit": "km"}), epochs, errors
        )
        fig, axes = plot._make_figure()
        for index, ax in enumerate(axes):
            assert np.allclose(ax.lines[0].get_ydata(), errors[:, index] / 1000.0)
        plt.close(fig)


class TestPropagatedFormalErrorsRSWComparison:
    def test_three_panels_overlay_one_curve_per_fit(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSWComparison(
            _cfg(), [epochs, epochs[::2]], [errors, errors[::2]], ["a", "b"]
        )
        fig, axes = plot._make_figure()

        assert len(axes) == 3
        assert [len(ax.lines) for ax in axes] == [2, 2, 2]
        assert axes[0].get_shared_x_axes().joined(axes[0], axes[2])
        assert [line.get_label() for line in axes[0].lines] == ["a", "b"]
        plt.close(fig)

    def test_unit_conversion_and_legend(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSWComparison(
            _cfg(
                axes={"unit": "km"},
                legend={"position": "bottom", "ncols": 2},
            ),
            [epochs, epochs],
            [errors, errors * 2],
            ["first", "second"],
        )
        fig, axes = plot._make_figure()

        assert np.allclose(axes[0].lines[0].get_ydata(), errors[:, 0] / 1000.0)
        assert len(fig.legends) == 1
        assert [text.get_text() for text in fig.legends[0].get_texts()] == [
            "first",
            "second",
        ]
        plt.close(fig)

    def test_default_labels_and_validation(self):
        epochs, errors = _arrays()
        plot = PropagatedFormalErrorsRSWComparison(
            _cfg(), [epochs, epochs], [errors, errors]
        )
        fig, axes = plot._make_figure()
        assert [line.get_label() for line in axes[0].lines] == ["Result 0", "Result 1"]
        plt.close(fig)

        with pytest.raises(ValueError, match="non-empty"):
            PropagatedFormalErrorsRSWComparison(_cfg(), [], [])
        with pytest.raises(ValueError, match="one of each"):
            PropagatedFormalErrorsRSWComparison(_cfg(), [epochs], [])
        with pytest.raises(ValueError, match="labels has"):
            PropagatedFormalErrorsRSWComparison(
                _cfg(), [epochs, epochs], [errors, errors], ["one"]
            )
