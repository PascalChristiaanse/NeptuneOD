"""Tests for deriving parameter display names from a saved fit.

An ``EstimationOutput`` carries no parameter identifiers, so a figure that
labels its parameters recovers them from the ``config.yaml`` the fit saved
beside its artifact.  These tests cover the two halves of that: the block layout
to display-name mapping, and the plotter-side override that applies it.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from orbitdet.estimation.estimators import ParameterBlock  # noqa: E402
from orbitdet.estimation.naming import (  # noqa: E402
    PARAMETER_DISPLAY_NAMES,
    parameter_name_overrides,
)
from orbitdet.visualization import CovarianceCorrelationPairGrid  # noqa: E402


class _FakeEstimationOutput:
    def __init__(self, covariance: np.ndarray):
        self.covariance = covariance


class _FakeContext:
    start_epoch = 0.0


def _covariance(n: int) -> np.ndarray:
    return np.eye(n) * 1e-8


def _plot(**overrides):
    n = overrides.pop("n_params", 7)
    base = {
        "rotate_to_rsw": False,
        "n_sigma": 1.0,
        "annotation": False,
        "decimal_places": 2,
        "cmap": "coolwarm",
        "figure": {"width": 6.0, "height": 6.0},
    }
    base.update(overrides)
    plot = CovarianceCorrelationPairGrid(
        OmegaConf.create(base), _FakeEstimationOutput(_covariance(n)), None, _FakeContext()
    )
    return plot._make_figure()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# -- block layout -> display names ------------------------------------------


def test_state_block_is_left_to_the_plotter():
    """The state labels depend on the figure's frame, so they are not derived."""
    layout = [ParameterBlock(key="initial_state", start=0, size=6)]
    assert parameter_name_overrides(layout) == {}


def test_scalar_block_is_named_at_its_start_index():
    layout = [
        ParameterBlock(key="initial_state", start=0, size=6),
        ParameterBlock(key="neptune_GM", start=6, size=1),
    ]
    assert parameter_name_overrides(layout) == {6: PARAMETER_DISPLAY_NAMES["neptune_GM"][0]}


def test_vector_block_is_named_entry_by_entry():
    layout = [
        ParameterBlock(key="initial_state", start=0, size=6),
        ParameterBlock(key="neptune_j2_j4", start=6, size=2),
    ]
    assert parameter_name_overrides(layout) == {
        6: PARAMETER_DISPLAY_NAMES["neptune_j2_j4"][0],
        7: PARAMETER_DISPLAY_NAMES["neptune_j2_j4"][1],
    }


def test_blocks_are_named_in_parameter_vector_order():
    """TudatPy puts the state first, then the scalars, then the vectors."""
    layout = [
        ParameterBlock(key="initial_state", start=0, size=6),
        ParameterBlock(key="neptune_GM", start=6, size=1),
        ParameterBlock(key="triton_GM", start=7, size=1),
        ParameterBlock(key="neptune_j2_j4", start=8, size=2),
    ]
    overrides = parameter_name_overrides(layout)
    assert overrides[6] == PARAMETER_DISPLAY_NAMES["neptune_GM"][0]
    assert overrides[7] == PARAMETER_DISPLAY_NAMES["triton_GM"][0]
    assert overrides[8] == PARAMETER_DISPLAY_NAMES["neptune_j2_j4"][0]
    assert overrides[9] == PARAMETER_DISPLAY_NAMES["neptune_j2_j4"][1]


def test_unknown_block_is_skipped_so_the_plotter_falls_back():
    layout = [ParameterBlock(key="some_new_parameter", start=6, size=1)]
    assert parameter_name_overrides(layout) == {}


def test_block_size_mismatch_is_an_error():
    """A stale display-name entry must fail rather than mislabel the figure."""
    layout = [ParameterBlock(key="neptune_GM", start=6, size=2)]
    with pytest.raises(ValueError, match="display names are configured"):
        parameter_name_overrides(layout)


def test_every_configured_key_has_names():
    """The map must cover every key the estimator can build."""
    from orbitdet.estimation.estimators import _ADDITIONAL_PARAMETER_DESCRIPTIONS

    assert set(PARAMETER_DISPLAY_NAMES) == set(_ADDITIONAL_PARAMETER_DESCRIPTIONS)


# -- plotter-side override --------------------------------------------------


def test_override_replaces_a_padded_name():
    """The reported case: index 6 is ``p6`` without the override."""
    _, axes = _plot(n_params=7)
    assert axes[6, 0].get_ylabel() == "p6"

    _, axes = _plot(n_params=7, parameter_name_overrides={6: "GM_neptune"})
    assert axes[6, 0].get_ylabel() == "GM_neptune"


def test_override_applies_on_top_of_configured_names():
    _, axes = _plot(
        n_params=7,
        parameter_names=["R", "S", "W", "v_R", "v_S", "v_W", "p6"],
        parameter_name_overrides={6: "GM_neptune"},
    )
    assert axes[6, 0].get_ylabel() == "GM_neptune"
    assert axes[0, 0].get_ylabel() == "R"


def test_override_outside_the_parameter_vector_is_ignored():
    """A stale override must not raise; the vector length is the fit's truth."""
    _, axes = _plot(n_params=7, parameter_name_overrides={6: "GM", 99: "stale"})
    assert axes[6, 0].get_ylabel() == "GM"


# -- script-side injection --------------------------------------------------


class _Plotter:
    """Stand-in for a plotter class, carrying only the flags the script reads."""

    def __init__(self, uses_parameter_names: bool):
        self.uses_parameter_names = uses_parameter_names


def _script_module():
    """Import ``scripts/plot_estimation_figure.py`` without running Hydra."""
    import importlib.util
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    added = str(scripts) not in sys.path
    if added:
        sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            "plot_estimation_figure", scripts / "plot_estimation_figure.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if added:
            sys.path.remove(str(scripts))
    return module


def test_script_skips_a_plotter_that_labels_no_parameters(tmp_path):
    module = _script_module()
    cfg = OmegaConf.create({"plotter": "ResidualRMSPerIteration"})
    assert module._with_derived_parameter_names(cfg, _Plotter(False), tmp_path) is cfg


def test_script_keeps_names_the_config_already_sets(tmp_path):
    module = _script_module()
    cfg = OmegaConf.create({"parameter_names": ["a", "b"]})
    assert module._with_derived_parameter_names(cfg, _Plotter(True), tmp_path) is cfg


def test_script_falls_back_when_the_fit_cannot_be_rebuilt(tmp_path):
    """A figure is downstream of the fit, so a stale config must not fail it."""
    module = _script_module()
    cfg = OmegaConf.create({"plotter": "CovarianceCorrelationPairGrid"})
    # No config.yaml in tmp_path, so the rebuild has nothing to load.
    assert module._with_derived_parameter_names(cfg, _Plotter(True), tmp_path) is cfg
