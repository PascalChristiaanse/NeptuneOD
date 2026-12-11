"""Tests for the ``ParameterHistoryComparison`` plotter."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from orbitdet.visualization.parameter_history_comparison import (  # noqa: E402
    MARKERS,
    ParameterHistoryComparison,
    _fraction_of_update,
    _ratio,
    _relative_change,
)


class _FakeOutput:
    """Stand-in for an ``EstimationOutput``: the plotter only reads the history."""

    def __init__(self, history):
        self.parameter_history = np.asarray(history, dtype=float)


def _cfg(**kwargs):
    return OmegaConf.create(kwargs)


def _outputs(*histories):
    return [_FakeOutput(history) for history in histories]


class TestNormalisation:
    def test_fraction_of_update_runs_from_zero_to_one(self):
        history = np.array([[1.0, 2.0, 3.0]])
        fraction = _fraction_of_update(history)
        assert fraction[0, 0] == pytest.approx(0.0)
        assert fraction[0, -1] == pytest.approx(1.0)
        assert fraction[0, 1] == pytest.approx(0.5)

    def test_fraction_of_update_is_bounded(self):
        """The whole point: no parameter can dominate the axis."""
        history = np.array([[1e-5, 1e-3, 1e5], [1e8, 1e8 + 1.0, 1e8 + 2.0]])
        fraction = _fraction_of_update(history)
        assert np.all(np.abs(fraction) <= 1.0 + 1e-12)

    def test_parameter_that_never_moves_is_zero(self):
        """A zero total change is a flat line, not a division by zero."""
        history = np.array([[5.0, 5.0, 5.0]])
        fraction = _fraction_of_update(history)
        assert np.all(fraction == 0.0)
        assert np.all(np.isfinite(fraction))

    def test_relative_change_divides_by_initial(self):
        history = np.array([[10.0, 11.0, 12.0]])
        relative = _relative_change(history)
        assert relative[0, 0] == pytest.approx(0.0)
        assert relative[0, 1] == pytest.approx(0.1)

    def test_relative_change_survives_a_zero_initial_value(self):
        history = np.array([[0.0, 1.0, 2.0]])
        relative = _relative_change(history)
        assert np.all(np.isfinite(relative))

    def test_ratio_is_one_at_the_start(self):
        history = np.array([[4.0, 8.0]])
        ratio = _ratio(history)
        assert ratio[0, 0] == pytest.approx(1.0)
        assert ratio[0, 1] == pytest.approx(2.0)


class TestParameterHistoryComparison:
    def test_one_line_per_parameter_per_fit(self):
        outputs = _outputs(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        )
        plot = ParameterHistoryComparison(_cfg(), outputs, ["a", "b"])
        fig, ax = plot._make_figure()
        # 2 parameters in the first fit + 3 in the second.
        assert len(ax.lines) == 5
        plt.close(fig)

    def test_two_legends(self):
        """Colour encodes the parameter, shape the estimation."""
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]])
        plot = ParameterHistoryComparison(_cfg(), outputs, ["a", "b"])
        fig, ax = plot._make_figure()
        assert len(fig.legends) == 2
        titles = [legend.get_title().get_text() for legend in fig.legends]
        assert titles == ["Parameter", "Estimation"]
        plt.close(fig)

    def test_parameter_legend_has_one_entry_per_parameter(self):
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        plot = ParameterHistoryComparison(_cfg(), outputs, ["a"])
        fig, ax = plot._make_figure()
        assert len(fig.legends[0].get_texts()) == 3
        plt.close(fig)

    def test_estimation_legend_has_one_entry_per_fit(self):
        outputs = _outputs([[1.0, 2.0]], [[1.0, 2.0]], [[1.0, 2.0]])
        plot = ParameterHistoryComparison(_cfg(), outputs, ["a", "b", "c"])
        fig, ax = plot._make_figure()
        labels = [text.get_text() for text in fig.legends[1].get_texts()]
        assert labels == ["a", "b", "c"]
        plt.close(fig)

    def test_each_fit_gets_its_own_marker(self):
        outputs = _outputs([[1.0, 2.0]], [[1.0, 2.0]], [[1.0, 2.0]])
        plot = ParameterHistoryComparison(_cfg(), outputs, ["a", "b", "c"])
        fig, ax = plot._make_figure()
        markers = [line.get_marker() for line in ax.lines]
        assert markers == MARKERS[:3]
        plt.close(fig)

    def test_same_parameter_keeps_its_colour_across_fits(self):
        """Colour is keyed on the parameter index, so index 0 is one colour."""
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]])
        plot = ParameterHistoryComparison(_cfg(), outputs, ["a", "b"])
        fig, ax = plot._make_figure()
        # Lines 0 and 2 are parameter 0 of each fit.
        assert ax.lines[0].get_color() == ax.lines[2].get_color()
        # Lines 0 and 1 are different parameters of the same fit.
        assert ax.lines[0].get_color() != ax.lines[1].get_color()
        plt.close(fig)

    def test_parameter_names_from_config(self):
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0]])
        plot = ParameterHistoryComparison(_cfg(parameter_names=["alpha", "beta"]), outputs, ["a"])
        fig, ax = plot._make_figure()
        labels = [text.get_text() for text in fig.legends[0].get_texts()]
        assert labels == ["alpha", "beta"]
        plt.close(fig)

    def test_extra_parameters_are_padded(self):
        """A fit with more parameters than the config names gets ``p<i>``."""
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        plot = ParameterHistoryComparison(_cfg(parameter_names=["alpha"]), outputs, ["a"])
        fig, ax = plot._make_figure()
        labels = [text.get_text() for text in fig.legends[0].get_texts()]
        assert labels == ["alpha", "p1", "p2"]
        plt.close(fig)

    def test_parameter_names_can_be_keyed_by_fit(self):
        """A sweep's fits estimate different sets, so names can differ per fit."""
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]])
        plot = ParameterHistoryComparison(
            _cfg(parameter_names={"a": ["x", "y"], "b": ["x", "z"]}),
            outputs,
            ["a", "b"],
        )
        fig, ax = plot._make_figure()
        # The first fit that has the index names it.
        labels = [text.get_text() for text in fig.legends[0].get_texts()]
        assert labels == ["x", "y"]
        plt.close(fig)

    def test_labels_must_match_the_number_of_fits(self):
        outputs = _outputs([[1.0, 2.0]], [[1.0, 2.0]])
        with pytest.raises(ValueError, match="labels has 1 entries"):
            ParameterHistoryComparison(_cfg(), outputs, ["only one"])

    def test_empty_outputs_raise(self):
        with pytest.raises(ValueError, match="non-empty"):
            ParameterHistoryComparison(_cfg(), [], [])

    def test_unknown_normalize_mode_raises(self):
        plot = ParameterHistoryComparison(_cfg(normalize="nonsense"), _outputs([[1.0, 2.0]]), ["a"])
        with pytest.raises(ValueError, match="Unknown normalize mode"):
            plot._make_figure()

    def test_unknown_y_scale_raises(self):
        plot = ParameterHistoryComparison(
            _cfg(axes={"y_scale": "nonsense"}), _outputs([[1.0, 2.0]]), ["a"]
        )
        with pytest.raises(ValueError, match="Unknown y_scale"):
            plot._make_figure()

    def test_default_normalisation_is_bounded(self):
        """The default must not let one parameter set the axis range."""
        # A parameter starting at 1e-5 would swamp a relative-change axis.
        outputs = _outputs([[1e-5, 1e-3, 1e5], [1e8, 1e8 + 1.0, 1e8 + 2.0]])
        plot = ParameterHistoryComparison(_cfg(), outputs, ["a"])
        fig, ax = plot._make_figure()
        for line in ax.lines:
            assert np.all(np.abs(line.get_ydata()) <= 1.0 + 1e-12)
        plt.close(fig)

    def test_half_height_paper_size(self):
        outputs = _outputs([[1.0, 2.0]])
        plot = ParameterHistoryComparison(
            _cfg(figure={"paper_size": "half_height"}), outputs, ["a"]
        )
        fig, ax = plot._make_figure()
        width, height = fig.get_size_inches()
        assert width == pytest.approx(8.27)
        assert height == pytest.approx(11.69 / 2)
        plt.close(fig)

    def test_fit_without_history_is_skipped(self):
        outputs = _outputs([[1.0, 2.0]], np.zeros((0, 0)))
        plot = ParameterHistoryComparison(_cfg(), outputs, ["a", "b"])
        fig, ax = plot._make_figure()
        assert len(ax.lines) == 1
        plt.close(fig)
