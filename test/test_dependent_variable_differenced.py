"""Tests for the array-based difference resampling.

``DifferencedDependentVariablesPerResult`` differences two saved dependent
variables on the flat arrays and resamples the result onto the first result's
epoch grid.  These tests pin the resampling behaviour: an identical grid is
returned untouched, and a different grid is interpolated column by column.
"""

from __future__ import annotations

import types

import numpy as np

from orbitdet.visualization.dependent_variable_differenced import (
    _resample_difference,
    wrap_to_pi,
)


def test_identical_grid_is_returned_unchanged():
    epochs = np.array([0.0, 10.0, 20.0])
    values = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    out_epochs, out_values = _resample_difference(epochs, values, epochs.copy())

    assert np.array_equal(out_epochs, epochs)
    assert np.array_equal(out_values, values)


def test_different_grid_is_interpolated_per_column():
    source = np.array([0.0, 10.0, 20.0])
    values = np.array([[0.0, 10.0], [10.0, 20.0], [20.0, 30.0]])
    target = np.array([0.0, 5.0, 15.0, 20.0])

    out_epochs, out_values = _resample_difference(source, values, target)

    assert np.array_equal(out_epochs, target)
    np.testing.assert_allclose(out_values[:, 0], [0.0, 5.0, 15.0, 20.0])
    np.testing.assert_allclose(out_values[:, 1], [10.0, 15.0, 25.0, 30.0])


def test_single_component_is_kept_two_dimensional():
    source = np.array([0.0, 10.0])
    values = np.array([[1.0], [3.0]])
    target = np.array([0.0, 5.0, 10.0])

    _, out_values = _resample_difference(source, values, target)

    assert out_values.shape == (3, 1)
    np.testing.assert_allclose(out_values[:, 0], [1.0, 2.0, 3.0])


# ----------------------------------------------------------------------
# Wrapping angular components
# ----------------------------------------------------------------------
#
# A difference in an angular element is only meaningful modulo a full turn.
# Without wrapping, a difference that crosses the branch cut draws as a jump
# across the whole panel and hides the drift underneath.  The between-pole
# equinoctial figure hits this: the two poles put Triton's node in slightly
# different places, so the raw difference in L runs through a full turn over the
# 200-year arc.


def test_wrap_to_pi_folds_a_full_turn_into_the_principal_branch():
    values = np.array([-2.0 * np.pi, -np.pi, 0.0, np.pi, 2.0 * np.pi, 3.0 * np.pi])

    wrapped = wrap_to_pi(values)

    np.testing.assert_allclose(wrapped, [0.0, -np.pi, 0.0, -np.pi, 0.0, -np.pi], atol=1e-12)


def test_wrap_to_pi_leaves_a_small_drift_untouched():
    """The drift the figure is meant to show must survive the wrap."""
    values = np.array([-1.85e-4, 0.0, 1.06e-3])

    np.testing.assert_allclose(wrap_to_pi(values), values, atol=1e-12)


def test_wrap_to_pi_keeps_the_result_in_the_principal_branch():
    values = np.linspace(-20.0, 20.0, 1001)

    wrapped = wrap_to_pi(values)

    assert wrapped.min() >= -np.pi
    assert wrapped.max() <= np.pi


# ----------------------------------------------------------------------
# Figure sizing
# ----------------------------------------------------------------------
#
# ``figure.paper_size`` is the size of the *whole* figure, not of each panel.
# ``DifferencedDependentVariables`` used to pass ``panels=number_of_plots`` to
# ``_figure_size``, which multiplies the height: a six-panel figure declared
# ``paper_size: half_height`` came out three A4 pages tall.  These tests pin the
# convention so the multiplication cannot come back.


class _Settings:
    """Stand-in for ``SingleDependentVariableSaveSettings``.

    The plotter reads ``dependent_variable_type``, ``associated_body`` and
    ``secondary_body`` for its titles, and compares settings by equality to find
    the variable's slice in the saved history.
    """

    def __init__(self, name: str):
        self.name = name
        self.dependent_variable_type = types.SimpleNamespace(name=name)
        self.associated_body = "Triton"
        self.secondary_body = "Neptune"

    def __eq__(self, other):
        return isinstance(other, _Settings) and other.name == self.name

    def __hash__(self):
        return hash(self.name)


class _Results:
    """The attributes the differenced plotter reads off a result."""

    def __init__(self, epochs, dependent_variables, settings):
        self.dependent_variable_history = dict(zip(epochs, dependent_variables))
        self.ordered_dependent_variable_settings = settings


def _six_panel_results(n_epochs: int = 50):
    """A result carrying one six-component variable, enough for a full figure."""
    epochs = np.linspace(0.0, 1.0e8, n_epochs)
    values = np.linspace(0.0, 1.0, n_epochs)[:, None] * np.arange(1.0, 7.0)
    return _Results(epochs, values, {(0, 6): _Settings("modified_equinoctial_state")})


def _build_six_panel_figure(monkeypatch, cfg, reference, comparisons):
    """Build a differenced figure from stub results.

    ``DifferencedDependentVariables`` validates that its results are
    ``prop.SimulationResults``, which is a pybind type that cannot be
    subclassed.  The module-level ``prop`` reference is stubbed so the stub
    results pass that check; nothing else in the plotter reads it.
    """
    import types

    from orbitdet.visualization import dependent_variable_differenced as module

    monkeypatch.setattr(module, "prop", types.SimpleNamespace(SimulationResults=object))
    settings = list(reference.ordered_dependent_variable_settings.values())[0]
    plot = module.DifferencedDependentVariables(
        cfg, reference, comparisons, settings, [settings] * len(comparisons)
    )
    return plot._make_figure()


def test_paper_size_is_the_whole_figure_not_per_panel(monkeypatch):
    """A six-panel figure declared ``half_height`` must be half an A4 page.

    The assertion is on the *built* figure, not on ``_figure_size``: the bug was
    in the call site passing ``panels=number_of_plots``, so a test that calls
    ``_figure_size`` directly would pass either way.
    """
    import matplotlib.pyplot as plt
    from omegaconf import OmegaConf

    from orbitdet.visualization.base import PAPER_SIZES

    cfg = OmegaConf.create({"figure": {"paper_size": "half_height"}})
    results = _six_panel_results()

    fig, axes = _build_six_panel_figure(monkeypatch, cfg, results, [results])
    try:
        assert len(axes) == 6, "the fixture must produce a six-panel figure"
        assert fig.get_size_inches().tolist() == list(PAPER_SIZES["half_height"])
    finally:
        plt.close(fig)


def test_between_results_paper_size_is_the_whole_figure(monkeypatch):
    """The between-results mode reuses the same class, so it inherits the fix."""
    import matplotlib.pyplot as plt
    from omegaconf import OmegaConf

    from orbitdet.visualization.base import PAPER_SIZES

    cfg = OmegaConf.create({"figure": {"paper_size": "half_height"}})
    reference = _six_panel_results()
    comparison = _six_panel_results()

    fig, axes = _build_six_panel_figure(monkeypatch, cfg, reference, [comparison])
    try:
        assert len(axes) == 6, "the fixture must produce a six-panel figure"
        assert fig.get_size_inches().tolist() == list(PAPER_SIZES["half_height"])
    finally:
        plt.close(fig)
