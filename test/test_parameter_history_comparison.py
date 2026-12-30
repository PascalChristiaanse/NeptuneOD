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


def _titles(axes):
    """Return the titles of the visible panels, in grid order."""
    return [ax.get_title() for ax in axes.ravel() if ax.get_visible()]


def _panel(axes, title):
    """Return the visible panel titled *title*."""
    for ax in axes.ravel():
        if ax.get_visible() and ax.get_title() == title:
            return ax
    raise AssertionError(f"no panel titled {title!r}")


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


class TestGrid:
    def test_one_panel_per_parameter(self):
        outputs = _outputs([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[1.0, 2.0], [3.0, 4.0]])
        plot = ParameterHistoryComparison(
            _cfg(parameter_names=["alpha", "beta"]), outputs, ["a", "b"]
        )
        fig, axes = plot._make_figure()
        assert _titles(axes) == ["alpha", "beta"]
        plt.close(fig)

    def test_parameter_a_fit_does_not_estimate_has_no_curve(self):
        """The second fit estimates only ``alpha``, so ``beta`` has one curve."""
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0]])
        plot = ParameterHistoryComparison(
            _cfg(parameter_names=["alpha", "beta"]), outputs, ["a", "b"]
        )
        fig, axes = plot._make_figure()
        assert len(_panel(axes, "alpha").lines) == 2
        assert len(_panel(axes, "beta").lines) == 1
        plt.close(fig)

    def test_parameter_no_fit_estimates_gets_no_panel(self):
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]])
        plot = ParameterHistoryComparison(
            _cfg(parameter_names=["alpha", "beta", "gamma"]), outputs, ["a", "b"]
        )
        fig, axes = plot._make_figure()
        assert _titles(axes) == ["alpha", "beta"]
        plt.close(fig)

    def test_panels_do_not_share_a_y_axis(self):
        """One exploding parameter must not set the scale of the others."""
        outputs = _outputs([[1.0, 2.0], [1.0, 1e6]])
        plot = ParameterHistoryComparison(
            _cfg(parameter_names=["small", "large"], normalize="none"), outputs, ["a"]
        )
        fig, axes = plot._make_figure()
        assert _panel(axes, "small").get_ylim() != _panel(axes, "large").get_ylim()
        plt.close(fig)

    def test_panels_share_the_x_axis(self):
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0]])
        plot = ParameterHistoryComparison(_cfg(parameter_names=["a", "b"]), outputs, ["fit"])
        fig, axes = plot._make_figure()
        assert _panel(axes, "a").get_xlim() == _panel(axes, "b").get_xlim()
        plt.close(fig)

    def test_grid_wraps_at_the_configured_column_count(self):
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        plot = ParameterHistoryComparison(
            _cfg(parameter_names=["a", "b", "c"], figure={"ncols": 2}), outputs, ["fit"]
        )
        fig, axes = plot._make_figure()
        assert axes.shape == (2, 2)
        # The unused cell of the last row is hidden rather than left blank.
        assert not axes[1, 1].get_visible()
        plt.close(fig)

    def test_parameter_blocks_name_the_rows(self):
        """The blocks decide the names, in parameter-vector order."""
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        plot = ParameterHistoryComparison(
            _cfg(
                parameter_blocks={
                    "initial_state": ["x", "y"],
                    "neptune_GM": ["GM"],
                },
            ),
            outputs,
            ["fit"],
            parameter_sets=[["initial_state", "neptune_GM"]],
        )
        fig, axes = plot._make_figure()
        assert _titles(axes) == ["x", "y", "GM"]
        plt.close(fig)

    def test_parameter_blocks_omit_parameters_a_fit_does_not_estimate(self):
        outputs = _outputs(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[1.0, 2.0], [3.0, 4.0]],
        )
        plot = ParameterHistoryComparison(
            _cfg(
                parameter_blocks={
                    "initial_state": ["x", "y"],
                    "neptune_GM": ["GM"],
                },
            ),
            outputs,
            ["with GM", "state only"],
            parameter_sets=[["initial_state", "neptune_GM"], ["initial_state"]],
        )
        fig, axes = plot._make_figure()
        assert _titles(axes) == ["x", "y", "GM"]
        assert len(_panel(axes, "GM").lines) == 1
        plt.close(fig)

    def test_parameter_blocks_are_deduplicated(self):
        """Two libration orders share their dominant term, so it is one panel."""
        outputs = _outputs(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 1.0], [2.0, 3.0]],
        )
        plot = ParameterHistoryComparison(
            _cfg(
                parameter_blocks={
                    "initial_state": ["x", "y"],
                    "librations_order1": ["a1", "d1"],
                    "librations_order2": ["a1", "d1", "a2", "d2"],
                },
            ),
            outputs,
            ["order 1", "order 2"],
            parameter_sets=[
                ["initial_state", "librations_order1"],
                ["initial_state", "librations_order2"],
            ],
        )
        fig, axes = plot._make_figure()
        assert _titles(axes) == ["x", "y", "a1", "d1", "a2", "d2"]
        # Both fits estimate the shared dominant term.
        assert len(_panel(axes, "a1").lines) == 2
        plt.close(fig)

    def test_mismatched_parameter_blocks_fall_back_to_parameter_names(self):
        """A config that disagrees with the fit must not mislabel a curve."""
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        plot = ParameterHistoryComparison(
            _cfg(
                parameter_blocks={"initial_state": ["x", "y"]},
                parameter_names=["alpha", "beta", "gamma"],
            ),
            outputs,
            ["fit"],
            parameter_sets=[["initial_state"]],
        )
        fig, axes = plot._make_figure()
        assert _titles(axes) == ["alpha", "beta", "gamma"]
        plt.close(fig)

    def test_parameter_sets_must_match_the_number_of_fits(self):
        outputs = _outputs([[1.0, 2.0]], [[1.0, 2.0]])
        with pytest.raises(ValueError, match="parameter_sets has 1 entries"):
            ParameterHistoryComparison(
                _cfg(), outputs, ["a", "b"], parameter_sets=[["initial_state"]]
            )


class TestEncodings:
    def test_each_fit_gets_its_own_colour_and_marker(self):
        outputs = _outputs([[1.0, 2.0]], [[1.0, 2.0]], [[1.0, 2.0]])
        plot = ParameterHistoryComparison(_cfg(parameter_names=["a"]), outputs, ["a", "b", "c"])
        fig, axes = plot._make_figure()
        lines = _panel(axes, "a").lines
        assert [line.get_marker() for line in lines] == MARKERS[:3]
        assert len({line.get_color() for line in lines}) == 3
        plt.close(fig)

    def test_a_fit_keeps_its_colour_across_panels(self):
        outputs = _outputs([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]])
        plot = ParameterHistoryComparison(
            _cfg(parameter_names=["a", "b"]), outputs, ["first", "second"]
        )
        fig, axes = plot._make_figure()
        assert _panel(axes, "a").lines[0].get_color() == _panel(axes, "b").lines[0].get_color()
        assert _panel(axes, "a").lines[0].get_color() != _panel(axes, "a").lines[1].get_color()
        plt.close(fig)

    def test_one_legend_entry_per_fit(self):
        outputs = _outputs([[1.0, 2.0]], [[1.0, 2.0]], [[1.0, 2.0]])
        plot = ParameterHistoryComparison(_cfg(), outputs, ["a", "b", "c"])
        fig, axes = plot._make_figure()
        assert len(fig.legends) == 1
        assert [text.get_text() for text in fig.legends[0].get_texts()] == ["a", "b", "c"]
        plt.close(fig)

    def test_legend_labels_come_from_the_parameter_labels(self):
        outputs = _outputs([[1.0, 2.0]], [[1.0, 2.0]])
        plot = ParameterHistoryComparison(
            _cfg(
                parameter_labels={"initial_state": "state", "neptune_GM": "GM"},
            ),
            outputs,
            ["state + neptune_GM", "state only"],
            parameter_sets=[["initial_state", "neptune_GM"], ["initial_state"]],
        )
        fig, axes = plot._make_figure()
        assert [text.get_text() for text in fig.legends[0].get_texts()] == [
            "state + GM",
            "state",
        ]
        plt.close(fig)

    def test_legend_can_be_disabled(self):
        outputs = _outputs([[1.0, 2.0]])
        plot = ParameterHistoryComparison(_cfg(legend={"enabled": False}), outputs, ["a"])
        fig, axes = plot._make_figure()
        assert not fig.legends
        plt.close(fig)


class TestConfiguration:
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
        outputs = _outputs([[1e-5, 1e-3, 1e5], [1e8, 1e8 + 1.0, 1e8 + 2.0]])
        plot = ParameterHistoryComparison(_cfg(parameter_names=["a", "b"]), outputs, ["a"])
        fig, axes = plot._make_figure()
        for ax in axes.ravel():
            for line in ax.lines:
                assert np.all(np.abs(line.get_ydata()) <= 1.0 + 1e-12)
        plt.close(fig)

    def test_half_height_paper_size(self):
        outputs = _outputs([[1.0, 2.0]])
        plot = ParameterHistoryComparison(
            _cfg(figure={"paper_size": "half_height"}), outputs, ["a"]
        )
        fig, axes = plot._make_figure()
        width, height = fig.get_size_inches()
        assert width == pytest.approx(8.27)
        assert height == pytest.approx(11.69 / 2)
        plt.close(fig)

    def test_fit_without_history_is_skipped(self):
        outputs = _outputs([[1.0, 2.0]], np.zeros((0, 0)))
        plot = ParameterHistoryComparison(_cfg(parameter_names=["a"]), outputs, ["a", "b"])
        fig, axes = plot._make_figure()
        assert len(_panel(axes, "a").lines) == 1
        plt.close(fig)
