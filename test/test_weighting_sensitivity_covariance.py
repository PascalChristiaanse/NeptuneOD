"""Tests for the weighting-sensitivity covariance-propagation wiring.

The three weighting-sensitivity chapters each propagate every scheme's fitted
covariance and overlay the results.  The propagation and the two comparison
figures are the same three rules in each chapter, differing only in the config
group and the folder, so these tests pin that each chapter declares all three
and that the configs they name compose.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]

#: The chapters that propagate a covariance per scheme, and the config group
#: each one's rules select.
CHAPTERS = {
    "weighting_sensitivity_ground_based": "weighting_sensitivity_ground_based",
    "weighting_sensitivity_voyager": "weighting_sensitivity_voyager",
    "weighting_sensitivity_gaia": "weighting_sensitivity_gaia",
}


@pytest.mark.parametrize("chapter", sorted(CHAPTERS))
class TestChapterDeclaresTheCovariancePipeline:
    @staticmethod
    def _text(chapter):
        return (_REPO / "workflow" / "chapters" / f"{chapter}.smk").read_text()

    def test_propagates_each_scheme(self, chapter):
        text = self._text(chapter)
        assert f"rule propagate_{chapter}_covariance:" in text
        assert "scripts/propagate_covariance.py" in text

    def test_draws_the_formal_error_comparison(self, chapter):
        text = self._text(chapter)
        assert f"rule plot_{chapter}_formal_errors_rsw_comparison:" in text
        assert "PropagatedFormalErrorsRSWComparison" not in text  # named by the config

    def test_draws_the_error_ratio_comparison(self, chapter):
        text = self._text(chapter)
        assert f"rule plot_{chapter}_error_ratio_comparison:" in text

    def test_all_target_includes_both_figures(self, chapter):
        text = self._text(chapter)
        assert f"{chapter}_formal_errors_rsw_comparison.pdf" in text
        assert f"{chapter}_error_ratio_comparison.pdf" in text


@pytest.mark.parametrize("chapter", sorted(CHAPTERS))
class TestCovarianceConfigsCompose:
    @staticmethod
    def _compose(name):
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(version_base=None, config_dir=str(_REPO / "conf")):
            return compose(config_name=name)

    def test_propagation_config(self, chapter):
        cfg = self._compose(f"{chapter}/calc_propagate_covariance")

        assert cfg.dependent_variable_index == 2
        assert cfg.step_days == 0.5
        assert cfg.start_date == "1950-1-1T12:00:00"
        assert cfg.end_date == "2050-1-1T12:00:00"

    def test_formal_error_figure_config(self, chapter):
        cfg = self._compose(f"{chapter}/fig_formal_errors_rsw_comparison")

        assert cfg.plotter == "PropagatedFormalErrorsRSWComparison"
        assert list(cfg.formal_errors) == []
        assert list(cfg.labels) == []

    def test_error_ratio_figure_config(self, chapter):
        cfg = self._compose(f"{chapter}/fig_error_ratio_comparison")

        assert cfg.plotter == "TrueToFormalErrorRatioComparison"
        assert list(cfg.formal_errors) == []
        assert list(cfg.labels) == []


# ----------------------------------------------------------------------
# The equinoctial difference figures
# ----------------------------------------------------------------------
#
# Each chapter draws the same departure from the kernel ephemeris twice: once
# decomposed into the RSW frame and once as modified equinoctial elements.  The
# equinoctial pair is the orbit-averaged view, so it is drawn per scheme and
# overlaid across schemes, exactly like the RSW pair.  These tests pin that each
# chapter declares both rules, that the estimation config saves the two
# equinoctial states the figures difference, and that the figure configs compose
# with the indices that select them.


@pytest.mark.parametrize("chapter", sorted(CHAPTERS))
class TestChapterDeclaresTheEquinoctialFigures:
    @staticmethod
    def _text(chapter):
        return (_REPO / "workflow" / "chapters" / f"{chapter}.smk").read_text()

    #: The ground-based chapter names its rules without the chapter prefix
    #: (``plot_weighting_sensitivity_rsw``), matching the rules it already had;
    #: the other two insert the chapter name after ``plot_weighting_sensitivity_``.
    @staticmethod
    def _rule(chapter, figure):
        if chapter == "weighting_sensitivity_ground_based":
            return f"rule plot_weighting_sensitivity_{figure}:"
        return f"rule plot_{chapter}_{figure}:"

    def test_draws_the_per_scheme_figure(self, chapter):
        text = self._text(chapter)
        assert self._rule(chapter, "equinoctial") in text
        assert f"conf/{chapter}/fig_equinoctial_difference.yaml" in text

    def test_draws_the_comparison(self, chapter):
        text = self._text(chapter)
        assert self._rule(chapter, "equinoctial_comparison") in text
        assert f"conf/{chapter}/fig_equinoctial_difference_comparison.yaml" in text

    def test_all_target_includes_both_figures(self, chapter):
        text = self._text(chapter)
        assert f"{chapter}_equinoctial_difference_comparison.pdf" in text
        # The per-scheme figure is reached through SCHEME_FIGURES.
        assert '"equinoctial_difference",' in text


@pytest.mark.parametrize("chapter", sorted(CHAPTERS))
class TestEquinoctialConfigsCompose:
    @staticmethod
    def _compose(name):
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(version_base=None, config_dir=str(_REPO / "conf")):
            return compose(config_name=name)

    def test_estimation_saves_both_equinoctial_states(self, chapter):
        cfg = self._compose(f"{chapter}/estimation")

        types = [entry.type for entry in cfg.dependent_variables]
        # The figures select these two by index, so their positions are part of
        # the contract: 4 is the kernel state, 5 the fitted one.
        assert types[4] == "modified_equinoctial_state"
        assert types[5] == "modified_equinoctial_state"
        assert cfg.dependent_variables[4].body == "Triton Spice"
        assert cfg.dependent_variables[5].body == "Triton"

    def test_per_scheme_figure_config(self, chapter):
        cfg = self._compose(f"{chapter}/fig_equinoctial_difference")

        assert cfg.plotter == "DifferencedDependentVariables"
        assert cfg.dependent_variable_index == 5
        assert cfg.comparison_dependent_variable_index == 4
        # Six panels on one page, and only L is an angle.
        assert cfg.figure.paper_size == "full"
        assert list(cfg.axes.wrap_components) == [5]

    def test_comparison_figure_config(self, chapter):
        cfg = self._compose(f"{chapter}/fig_equinoctial_difference_comparison")

        assert cfg.plotter == "DifferencedDependentVariablesPerResult"
        assert cfg.dependent_variable_index == 5
        assert cfg.comparison_dependent_variable_index == 4
        assert list(cfg.simulation_results) == []
        assert list(cfg.labels) == []
