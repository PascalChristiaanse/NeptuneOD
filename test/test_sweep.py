"""Tests for the parameter-combination sweep comparison table.

The sweep's specifications are declared by the parameter-sweeps Snakefile, not
by the library, so these tests pin the generic machinery: the convergence
reading (a fit's residual trajectory, not its termination message), the
truth-table extraction from a specification mapping, and the table's row order
and missing-fit handling.  The enumeration itself is exercised end-to-end by the
toy pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from snakemake.utils import Paramspace

from orbitdet.analysis.tables import (
    COMPARISON_COLUMNS,
    SweepComparisonTable,
    build_sweep_frame,
    read_convergence,
    specification_cells,
    specification_columns,
    summarise_fit,
)
from orbitdet.sweep_slugs import (
    PARAMETER_SLUGS,
    parameter_keys,
    slugify_columns,
    specification_slug,
)

#: A fit that stopped without printing the iteration cap.  The only stop
#: condition that can produce this is ``minimum_residual_change``, which is
#: direct evidence that the residual had stopped moving.
_CONVERGED_LOG = """Calculating residuals and partials 108
Current residual: 34576.3
Calculating residuals and partials 108
Current residual: 34576.2
Best iteration: 4 out of 4
Rms residual from best iteration: 34576.2
Cost function from best iteration: 1.38865e-07
"""

#: A fit that hit the iteration cap while the residual was still falling by more
#: than a percent per iteration: the parameters were still moving, so it did not
#: converge, however small its residual.
_ITERATION_LIMIT_LOG = """Calculating residuals and partials 108
Current residual: 760544
Calculating residuals and partials 108
Current residual: 76098.5
Calculating residuals and partials 108
Current residual: 20000.0
Calculating residuals and partials 108
Current residual: 5000.0
Calculating residuals and partials 108
Current residual: 900.0
Maximum number of iterations reached
Best iteration: 5 out of 5
Rms residual from best iteration: 900.0
"""

#: A fit that hit the iteration cap *after* its residual plateaued.  This is the
#: common case for a sweep and the one the cap cannot judge: the best iteration
#: is reached early and every later iteration wanders around it.  The fit is
#: converged; the cap line is an artifact of the checker's stop conditions, two
#: of which cannot fire at all and one of which is an absolute threshold.
_PLATEAU_AT_CAP_LOG = """Calculating residuals and partials 108
Current residual: 1.24834e7
Calculating residuals and partials 108
Current residual: 38503.5
Calculating residuals and partials 108
Current residual: 542.897
Calculating residuals and partials 108
Current residual: 237.068
Calculating residuals and partials 108
Current residual: 253.81
Calculating residuals and partials 108
Current residual: 259.341
Calculating residuals and partials 108
Current residual: 478.145
Maximum number of iterations reached
Best iteration: 3 out of 7
Rms residual from best iteration: 237.068
"""

#: A fit the checker stopped, but whose best iteration is no better than its
#: starting parameters: it never converged on anything.
_NO_IMPROVEMENT_LOG = """Calculating residuals and partials 108
Current residual: 34576.2
Calculating residuals and partials 108
Current residual: 34576.2
Best iteration: 2 out of 2
Rms residual from best iteration: 34576.2
"""

#: A fit that got worse: the best iteration is above the starting residual.
_WORSE_LOG = """Calculating residuals and partials 108
Current residual: 1000.0
Calculating residuals and partials 108
Current residual: 5000.0
Best iteration: 2 out of 2
Rms residual from best iteration: 5000.0
"""


class _FakeOutput:
    """Minimal stand-in carrying the attributes the summary reads."""

    def __init__(self, residuals, n_parameters: int = 6):
        self.final_residuals = np.asarray(residuals, dtype=float)
        self.final_parameters = np.zeros(n_parameters)


_GRAVITY_SPECS = [
    {
        "slug": "gravity_baseline",
        "label": "gravity_baseline",
        "neptune_GM": False,
        "triton_GM": False,
        "neptune_j2_j4": False,
    },
    {
        "slug": "gravity_nep_GM",
        "label": "gravity_nep_GM",
        "neptune_GM": True,
        "triton_GM": False,
        "neptune_j2_j4": False,
    },
    {
        "slug": "gravity_tri_GM",
        "label": "gravity_tri_GM",
        "neptune_GM": False,
        "triton_GM": True,
        "neptune_j2_j4": False,
    },
]

_POLE_SPECS = [
    {
        "slug": "pole_baseline",
        "label": "pole_baseline",
        "iau_rotation_model_pole": False,
        "iau_rotation_model_pole_rate": False,
        "iau_rotation_model_pole_librations_order1": False,
        "iau_rotation_model_pole_librations_order2": False,
    },
    {
        "slug": "pole_pole_rate_librations_order2",
        "label": "pole_pole_rate_librations_order2",
        "iau_rotation_model_pole": True,
        "iau_rotation_model_pole_rate": True,
        "iau_rotation_model_pole_librations_order1": False,
        "iau_rotation_model_pole_librations_order2": True,
    },
]


class TestSpecificationCells:
    def test_slug_and_label_are_not_cells(self):
        cells = specification_cells(_GRAVITY_SPECS[1])
        assert "slug" not in cells
        assert "label" not in cells
        assert cells == {"neptune_GM": True, "triton_GM": False, "neptune_j2_j4": False}

    def test_columns_are_the_union_in_first_seen_order(self):
        specifications = [
            {"slug": "a", "x": True},
            {"slug": "b", "y": True, "x": False},
        ]
        assert specification_columns(specifications) == ("x", "y")

    def test_columns_of_a_heterogeneous_group_are_complete(self):
        # A specification that omits a column must not shrink the table.
        specifications = [{"slug": "a", "x": True}, {"slug": "b"}]
        assert specification_columns(specifications) == ("x",)


def _log(residuals, *, capped: bool = True) -> str:
    """Build a solver log from a per-iteration residual trajectory.

    The best iteration and its residual are derived the way the estimator
    derives them: the first residual is the starting one, and the best is the
    smallest.  Keeping the fixture in sync with the trajectory means a test
    states the behaviour it wants and nothing else.
    """
    best_index = int(np.argmin(residuals))
    lines = ["Calculating residuals and partials 108"]
    for value in residuals:
        lines.append(f"Current residual: {value!r}")
    if capped:
        lines.append("Maximum number of iterations reached")
    lines.append(f"Best iteration: {best_index} out of {len(residuals) - 1}")
    lines.append(f"Rms residual from best iteration: {min(residuals)!r}")
    return "\n".join(lines) + "\n"


class TestReadConvergence:
    """The verdict reads the residual trajectory, not the termination message.

    The termination message cannot be used as the verdict: of the four stop
    conditions of Tudat's ``EstimationConvergenceChecker``,
    ``number_of_iterations_without_improvement`` is dead code (a signed/unsigned
    underflow in its criterion) and ``minimum_residual`` defaults to an absolute
    ``1e-20`` that a kilometres-scale observable can never reach.  That leaves
    ``minimum_residual_change``, which is absolute too, so it cannot be set to
    work for every specification of a sweep.  A converged fit therefore
    routinely ends on the iteration cap.  These tests pin that reading.
    """

    def test_checker_stopped_fit_is_converged(self):
        # No cap line: ``minimum_residual_change`` stopped it, which is direct
        # evidence that the residual had stopped moving.
        assert read_convergence(_CONVERGED_LOG) == (True, 4, 4)

    def test_iteration_limit_with_falling_residual_is_not_converged(self):
        # The cap ended it while the residual was still falling by more than a
        # percent per iteration, so the parameters were still moving.
        assert read_convergence(_ITERATION_LIMIT_LOG) == (False, 5, 5)

    def test_iteration_limit_after_a_plateau_is_converged(self):
        # The case that matters: the best iteration was reached early and every
        # later iteration wanders around it.  The cap fired, but the fit had
        # converged, and reporting it as not converged is the bug this fixes.
        assert read_convergence(_PLATEAU_AT_CAP_LOG) == (True, 3, 7)

    def test_unreadable_log_is_not_converged(self):
        assert read_convergence("") == (False, None, None)

    def test_fit_that_never_improved_is_not_converged(self):
        # The checker fired, but the best iteration is no better than the start,
        # so the fit settled on its initial parameters rather than converging.
        assert read_convergence(_NO_IMPROVEMENT_LOG) == (False, 2, 2)

    def test_fit_that_got_worse_is_not_converged(self):
        assert read_convergence(_WORSE_LOG) == (False, 2, 2)

    def test_log_without_a_best_residual_is_not_converged(self):
        log = "Current residual: 100.0\nBest iteration: 2 out of 2\n"
        assert read_convergence(log) == (False, 2, 2)

    def test_plateau_window_is_configurable(self):
        # Each iteration gains 1% of the previous one.  A one-step window sees
        # 1% and calls it plateaued; the default three-step window compounds it
        # to ~3% and calls it still falling.
        log = _log([1.0 * 0.99**exponent for exponent in range(5)])
        assert read_convergence(log, plateau_window=1)[0] is True
        assert read_convergence(log)[0] is False

    @pytest.mark.parametrize(
        "step, expected",
        [
            # Each further iteration gains 0.5%: inside the 2% tolerance, so the
            # fit has stopped materially improving and is converged.  0.5% of a
            # 1e2 residual is 0.5, and 0.5% of a 1e7 residual is 5e4 -- the same
            # verdict, because the criterion is fractional.
            (0.005, True),
            # Each further iteration gains 3%: outside the tolerance, so the fit
            # is still falling and has not converged.
            (0.03, False),
        ],
    )
    @pytest.mark.parametrize("scale", [1e2, 1e7])
    def test_plateau_is_scale_free(self, scale, step, expected):
        # The same fractional trajectory must reach the same verdict at the
        # residual scale of a converged pole fit (~1e2) and of a fit whose
        # observable is in metres (~1e7).  An absolute tolerance cannot do this,
        # which is the whole reason the criterion is fractional.
        residuals = [scale * (1.0 - step) ** exponent for exponent in range(5)]
        assert read_convergence(_log(residuals))[0] is expected


class TestSummariseFit:
    def test_row_carries_truth_table_and_statistics(self):
        specification = _GRAVITY_SPECS[1]
        output = _FakeOutput([3.0, 4.0, 0.0, 0.0, 0.0, 0.0])
        row = summarise_fit(specification, output, _CONVERGED_LOG)

        assert row["specification"] == "gravity_nep_GM"
        assert row["neptune_GM"] is True
        assert row["triton_GM"] is False
        assert row["converged"] is True
        assert row["n_parameters"] == 6
        assert row["n_residuals"] == 6
        assert row["rms"] == pytest.approx(np.sqrt((9 + 16) / 6))
        assert row["max_abs"] == pytest.approx(4.0)
        # Two observations of three components: R = [3, 0], S = [4, 0], W = [0, 0].
        assert row["rms_R"] == pytest.approx(np.sqrt(9 / 2))
        assert row["rms_S"] == pytest.approx(np.sqrt(16 / 2))
        assert row["rms_W"] == pytest.approx(0.0)

    def test_pole_row_carries_libration_order(self):
        specification = _POLE_SPECS[1]
        row = summarise_fit(specification, _FakeOutput([1.0, 1.0, 1.0]), _CONVERGED_LOG)
        assert row["iau_rotation_model_pole_librations_order1"] is False
        assert row["iau_rotation_model_pole_librations_order2"] is True
        assert row["iau_rotation_model_pole"] is True
        assert row["iau_rotation_model_pole_rate"] is True


class TestBuildSweepFrame:
    def _rows(self, specifications):
        return [
            {
                "specification": specification["slug"],
                "label": specification["label"],
                **specification_cells(specification),
                "converged": True,
                "rms": float(index),
            }
            for index, specification in enumerate(specifications)
        ]

    def test_rows_follow_the_specification_order(self):
        rows = list(reversed(self._rows(_GRAVITY_SPECS)))
        frame = build_sweep_frame(_GRAVITY_SPECS, rows)
        assert list(frame["specification"]) == [s["slug"] for s in _GRAVITY_SPECS]

    def test_missing_fit_is_listed_as_not_converged(self):
        rows = self._rows(_GRAVITY_SPECS)[1:]
        frame = build_sweep_frame(_GRAVITY_SPECS, rows)
        missing = frame[frame["specification"] == _GRAVITY_SPECS[0]["slug"]].iloc[0]
        assert bool(missing["converged"]) is False
        assert np.isnan(missing["rms"])

    def test_columns_are_present(self):
        frame = build_sweep_frame(_POLE_SPECS, self._rows(_POLE_SPECS))
        for column in COMPARISON_COLUMNS:
            assert column in frame.columns
        columns = specification_columns(_POLE_SPECS)
        assert list(frame.columns[: len(columns) + 3]) == [
            "specification",
            "label",
            *columns,
            "converged",
        ]

    def test_table_builds_the_same_frame(self):
        rows = self._rows(_GRAVITY_SPECS)
        table = SweepComparisonTable(_GRAVITY_SPECS, rows)
        pd.testing.assert_frame_equal(table._build(), build_sweep_frame(_GRAVITY_SPECS, rows))
        assert table.name == "sweep_comparison"


# -- The parameter-sweep CSVs ----------------------------------------------
#
# The sweep is a CSV per group: a row per fit, a column per parameter.  These
# tests pin the row count and the mutual exclusion of the libration orders,
# which is the one invariant a hand-written CSV can break.

_SWEEPS = Path(__file__).resolve().parents[1] / "conf" / "parameter_sweeps"


class TestSweepCsv:
    def test_gravity_has_every_combination_of_three_parameters(self):
        frame = pd.read_csv(_SWEEPS / "gravity.csv")
        assert len(frame) == 8
        assert len(frame.drop_duplicates()) == 8
        assert list(frame.columns) == ["neptune_GM", "triton_GM", "neptune_j2_j4"]

    def test_pole_has_every_combination_of_two_parameters_and_three_orders(self):
        frame = pd.read_csv(_SWEEPS / "pole.csv")
        assert len(frame) == 12
        assert len(frame.drop_duplicates()) == 12

    def test_libration_orders_are_never_combined(self):
        frame = pd.read_csv(_SWEEPS / "pole.csv")
        both = (
            frame["iau_rotation_model_pole_librations_order1"]
            & frame["iau_rotation_model_pole_librations_order2"]
        )
        assert not both.any()

    def test_every_column_is_boolean(self):
        for name in ("gravity", "pole"):
            frame = pd.read_csv(_SWEEPS / f"{name}.csv")
            assert all(frame[column].isin([True, False]).all() for column in frame.columns)


# -- File-name slugs --------------------------------------------------------
#
# The CSV columns are the Hydra config keys, so they are descriptive; the folder
# and figure names use the short tokens of ``orbitdet.sweep_slugs``.  These
# tests pin the two properties the upload depends on: the slug is short enough
# for a figure name, and it still round-trips to the config keys.


class TestSweepSlugs:
    def test_every_column_has_a_slug(self):
        for name in ("gravity", "pole"):
            frame = pd.read_csv(_SWEEPS / f"{name}.csv")
            assert set(frame.columns) <= set(PARAMETER_SLUGS)

    def test_unknown_column_is_rejected(self):
        frame = pd.DataFrame({"not_a_parameter": [True]})
        with pytest.raises(ValueError, match="not_a_parameter"):
            slugify_columns(frame)

    def test_slug_round_trips_to_the_config_keys(self):
        """A slug parsed by Paramspace must name the same parameters as the row."""
        for name in ("gravity", "pole"):
            frame = pd.read_csv(_SWEEPS / f"{name}.csv")
            space = Paramspace(
                slugify_columns(frame),
                filename_params="*",
                single_wildcard="sweep_spec",
                param_sep="-",
            )
            for row in frame.to_dict("records"):
                slug = specification_slug(row)
                assert slug in set(space.instance_patterns)
                assert parameter_keys(space.instance({"sweep_spec": slug})) == {
                    column: bool(value) for column, value in row.items()
                }

    def test_figure_names_fit_the_upload_limit(self):
        """A figure name is the rule prefix plus the slug plus ``.pdf``."""
        prefix = "parameter_sweeps_rsw_correlations_pole_"
        for name in ("gravity", "pole"):
            frame = pd.read_csv(_SWEEPS / f"{name}.csv")
            for row in frame.to_dict("records"):
                stem = f"{prefix}{specification_slug(row)}.pdf"
                assert len(stem) <= 150, stem


# -- Chapter independence ---------------------------------------------------
#
# The sweep fits the same synthetic observations the initial state estimation
# stage fits, but it must not *consume* that stage's artifacts or compose its
# experiment config.  A shared artifact put the initial state chapter's rules in
# the sweep's DAG, so re-running that collection invalidated every sweep fit for
# no reason.  These tests pin the decoupling: the sweep owns its collection and
# its estimation base, and neither reaches into the other chapter.

_REPO = Path(__file__).resolve().parents[1]
_INITIAL_STATE_EXPERIMENT = (
    _REPO / "conf" / "initial_state_estimation" / "estimation_pole_models.yaml"
)


class TestSweepIsIndependentOfInitialStateEstimation:
    def test_sweep_chapter_reads_no_initial_state_artifact(self):
        text = (_REPO / "workflow" / "chapters" / "parameter_sweeps.smk").read_text()
        assert "INITIAL_ESTIMATION_FOLDER" not in text
        assert "prefit_observations" not in text

    def test_sweep_chapter_builds_its_own_collection(self):
        text = (_REPO / "workflow" / "chapters" / "parameter_sweeps.smk").read_text()
        assert "rule generate_parameter_sweep_observations:" in text
        assert "PARAMETER_SWEEP_COLLECTION_FOLDER" in text

    def test_gm_sweep_scores_against_the_sweep_collection(self):
        text = (_REPO / "workflow" / "chapters" / "gm_sweep.smk").read_text()
        assert "INITIAL_ESTIMATION_FOLDER" not in text
        assert "PARAMETER_SWEEP_COLLECTION_FOLDER" in text

    @pytest.mark.parametrize(
        "config",
        [
            "estimation_sweep_gravity",
            "estimation_sweep_pole",
            "fig_rsw_correlations_sweep_gravity",
            "fig_rsw_correlations_sweep_pole",
            "fig_rsw_sweep_gravity",
            "fig_rsw_sweep_pole",
            "fig_rsw_sweep_fit",
            "fig_parameter_history_gravity",
            "fig_parameter_history_pole",
            "fig_specification_curve_gravity",
            "fig_specification_curve_pole",
            "coll_synthetic",
        ],
    )
    def test_sweep_config_does_not_compose_the_initial_state_experiment(self, config):
        """Editing the initial state experiment must not invalidate a sweep fit."""
        from orbitdet.reproducibility import hydra_dependencies

        dependencies = hydra_dependencies(str(_SWEEPS / f"{config}.yaml"))

        assert str(_INITIAL_STATE_EXPERIMENT) not in dependencies

    @pytest.mark.parametrize(
        "config",
        [
            "fig_rsw_correlations_gm_sweep_state_gm_nep_gm_tri",
            "fig_rsw_correlations_gm_sweep_state_plus_neptune_GM",
            "fig_rsw_correlations_gm_sweep_state_plus_triton_GM",
        ],
    )
    def test_gm_sweep_figure_does_not_compose_the_initial_state_experiment(self, config):
        from orbitdet.reproducibility import hydra_dependencies

        dependencies = hydra_dependencies(str(_REPO / "conf" / "gm_sweep" / f"{config}.yaml"))

        assert str(_INITIAL_STATE_EXPERIMENT) not in dependencies
