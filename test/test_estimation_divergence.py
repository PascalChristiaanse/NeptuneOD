"""Tests for the divergence sidecar and the consumers that read it.

A fit whose parameters are not separately observable diverges: the normal
matrix is singular, the least-squares step explodes, and the resulting
parameters cannot be propagated.  The stage records that in a JSON sidecar
instead of failing, so these tests pin the three things that makes safe:

* the sidecar is written and read back, and its absence means "no divergence";
* a genuine error is *not* mistaken for a divergence, so a real bug still fails
  the stage;
* the consumers that would otherwise load a missing artifact handle the sidecar
  instead of raising ``FileNotFoundError``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from orbitdet.analysis.tables import PARAMETER_COLUMNS
from orbitdet.estimation import (
    DIVERGENCE_FILENAME,
    divergence_report_path,
    is_divergence,
    read_divergence_report,
    summarise_solver_log,
    write_divergence_report,
)

#: The tail of a real diverged fit's solver log: the parameters run away, the
#: propagator reports a non-finite state, and the arc is truncated.
_DIVERGED_LOG = (
    "Calculating residuals and partials 138063\n"
    "Warning when performing least squares, condition number is 9.32808e+16\n"
    "Current residual: 1.14654e+07\n"
    "Parameter update     69969.3       300490       689990      2.73808      14.8978     "
    "-7.11114 -2.18364e+13 -2.18364e+13\n"
    "Calculating residuals and partials 138063\n"
    "Warning when performing least squares, condition number is 1.39718e+17\n"
    "Current residual: 2.17972e+13\n"
    "Parameter update 7.44425e+11 -8.27505e+11 -1.48684e+12     -3103.97      8017.39      "
    "9995.11 -1.31524e+19 -1.31524e+19\n"
    "Calculating residuals and partials 138063\n"
    "Warning when performing least squares, condition number is 2.06876e+16\n"
    "Current residual: 1.64434e+13\n"
    "Parameter update-5.73274e+11  1.46104e+12  1.89545e+12      3218.19     -6529.32     "
    "-8964.05  5.70094e+20  5.70094e+20\n"
    "Error when computing system state derivative. State vector contains Inf\n"
    "Error, propagation terminated at t=-1520138400.000000, returning propagation data up to "
    "current time.\n"
)

#: The exception the estimator raises once the arc has been truncated.
_DIVERGED_ERROR = RuntimeError(
    "Error computing observation of type RelativeCartesianPosition with link ends "
    "observed body: (Triton); observer: (Neptune) at epoch -3124137600.000000."
)


class TestSummariseSolverLog:
    def test_reads_the_last_iteration(self):
        summary = summarise_solver_log(_DIVERGED_LOG)

        assert summary["n_iterations"] == 3
        assert summary["last_residual"] == pytest.approx(1.64434e13)
        assert summary["last_parameter_update"][-1] == pytest.approx(5.70094e20)
        assert len(summary["last_parameter_update"]) == 8
        assert summary["condition_numbers"] == pytest.approx([9.32808e16, 1.39718e17, 2.06876e16])

    def test_parses_a_negative_first_update(self):
        """The solver prints no space before a negative number."""
        summary = summarise_solver_log("Current residual: 1.0\nParameter update-5.7e+11  1.4e+12\n")

        assert summary["last_parameter_update"] == pytest.approx([-5.7e11, 1.4e12])

    def test_empty_log_yields_an_empty_summary(self):
        summary = summarise_solver_log("")

        assert summary["n_iterations"] == 0
        assert summary["last_residual"] is None
        assert summary["last_parameter_update"] is None
        assert summary["condition_numbers"] == []


class TestIsDivergence:
    def test_recognises_a_non_finite_state(self):
        assert is_divergence(_DIVERGED_ERROR, _DIVERGED_LOG)

    def test_recognises_a_truncated_propagation(self):
        assert is_divergence(RuntimeError("boom"), "Error, propagation terminated at t=-1.0")

    def test_recognises_the_marker_in_the_exception_alone(self):
        assert is_divergence(RuntimeError("State vector contains Inf"), "")

    def test_a_missing_kernel_is_not_a_divergence(self):
        """A genuine error must still fail the stage."""
        error = RuntimeError("BODY10_RADII could not be found")

        assert not is_divergence(error, "Calculating residuals and partials 108\n")

    def test_an_empty_log_is_not_a_divergence(self):
        assert not is_divergence(_DIVERGED_ERROR, "")


class TestDivergenceReport:
    def test_absent_sidecar_means_no_divergence(self, tmp_path):
        assert read_divergence_report(tmp_path) is None

    def test_round_trips_the_verdict(self, tmp_path):
        path = write_divergence_report(tmp_path, _DIVERGED_ERROR, log_text=_DIVERGED_LOG)

        assert path == divergence_report_path(tmp_path)
        assert path.name == DIVERGENCE_FILENAME

        report = read_divergence_report(tmp_path)
        assert report["converged"] is False
        assert report["reason"] == "diverged"
        assert report["exception"]["type"] == "RuntimeError"
        assert "RelativeCartesianPosition" in report["exception"]["message"]
        assert report["solver_log"]["n_iterations"] == 3

    def test_records_the_traceback(self, tmp_path):
        try:
            raise _DIVERGED_ERROR
        except RuntimeError as error:
            write_divergence_report(tmp_path, error, log_text=_DIVERGED_LOG)

        report = read_divergence_report(tmp_path)
        assert "Traceback" in report["exception"]["traceback"]

    def test_creates_the_directory(self, tmp_path):
        nested = tmp_path / "a" / "b"

        write_divergence_report(nested, _DIVERGED_ERROR)

        assert divergence_report_path(nested).is_file()

    def test_unreadable_sidecar_is_reported_as_diverged(self, tmp_path):
        """A verdict that cannot be read must not be mistaken for a success."""
        divergence_report_path(tmp_path).write_text("{not json")

        report = read_divergence_report(tmp_path)

        assert report is not None
        assert report["converged"] is False

    def test_sidecar_is_valid_json(self, tmp_path):
        write_divergence_report(tmp_path, _DIVERGED_ERROR, log_text=_DIVERGED_LOG)

        json.loads(divergence_report_path(tmp_path).read_text())


class TestEmptyParameterTable:
    """A diverged fit has no parameters, so its table is published empty."""

    def test_empty_frame_renders_as_a_comment(self):
        from omegaconf import OmegaConf

        from orbitdet.analysis.tables import build_writers

        frame = pd.DataFrame(columns=list(PARAMETER_COLUMNS))
        writers = build_writers(OmegaConf.create({"styles": ["booktabs"]}))

        rendered = writers["booktabs"].render(frame)

        assert rendered.strip() == "% No data."

    def test_publishes_every_declared_file(self, tmp_path, monkeypatch):
        from omegaconf import OmegaConf

        from orbitdet.analysis.tables import TableView, build_writers
        from orbitdet.analysis.tables import view as view_module

        class _Runtime:
            output_dir = str(tmp_path)

        class _HydraConfig:
            @staticmethod
            def get():
                return type("Cfg", (), {"runtime": _Runtime()})()

        monkeypatch.setattr(view_module, "HydraConfig", _HydraConfig)

        frame = pd.DataFrame(columns=list(PARAMETER_COLUMNS))
        writers = build_writers(OmegaConf.create({"styles": ["booktabs", "aa"]}))
        TableView(frame, name="parameter_change", writers=writers).publish()

        assert (tmp_path / "parameter_change.csv").is_file()
        assert (tmp_path / "parameter_change.md").is_file()
        assert (tmp_path / "parameter_change_booktabs.tex").is_file()
        assert (tmp_path / "parameter_change_aa.tex").is_file()


class TestOverlaySkipsDivergedFits:
    """An overlay drops the diverged fits and their labels, and draws the rest."""

    @staticmethod
    def _module():
        """Import ``scripts/plot_simulation_figure.py`` without running Hydra."""
        import importlib.util
        import sys

        scripts = Path(__file__).resolve().parents[1] / "scripts"
        # The script imports its sibling ``_figure_common`` by bare name, which
        # is how Snakemake runs it; put the scripts directory on the path so the
        # import resolves here too.  It is removed again afterwards, because a
        # lingering ``scripts/`` entry changes how other modules resolve their
        # own entry points.
        added = str(scripts) not in sys.path
        if added:
            sys.path.insert(0, str(scripts))
        try:
            spec = importlib.util.spec_from_file_location(
                "plot_simulation_figure", scripts / "plot_simulation_figure.py"
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            if added:
                sys.path.remove(str(scripts))
        return module

    def test_diverged_indices_finds_the_sidecar(self, tmp_path):
        module = self._module()
        good = tmp_path / "good"
        bad = tmp_path / "bad"
        good.mkdir()
        bad.mkdir()
        write_divergence_report(bad, _DIVERGED_ERROR, log_text=_DIVERGED_LOG)

        paths = [
            str(good / "final_iteration_simulation_results.tudat"),
            str(bad / "final_iteration_simulation_results.tudat"),
        ]

        assert module._diverged_indices(paths) == {1}

    def test_labels_are_filtered_with_the_results(self, tmp_path, monkeypatch):
        """A dropped fit must drop its label too, or the curves are mislabelled."""
        from omegaconf import OmegaConf

        module = self._module()
        good = tmp_path / "good"
        bad = tmp_path / "bad"
        good.mkdir()
        bad.mkdir()
        write_divergence_report(bad, _DIVERGED_ERROR, log_text=_DIVERGED_LOG)

        paths = [str(good / "r.tudat"), str(bad / "r.tudat"), str(good / "r2.tudat")]
        cfg = OmegaConf.create({"simulation_results": paths, "labels": ["a", "b", "c"]})

        # The loader is exercised separately; here only the label bookkeeping
        # matters, so the results are stubbed out.
        monkeypatch.setattr(module, "_load_results", lambda _cfg: ["result-a", "result-c"])

        results, labels = module._load_results_with_labels(cfg)

        assert results == ["result-a", "result-c"]
        assert labels == ["a", "c"]

    def test_no_labels_stays_none(self, tmp_path, monkeypatch):
        from omegaconf import OmegaConf

        module = self._module()
        cfg = OmegaConf.create({"simulation_results": [str(tmp_path / "r.tudat")]})
        monkeypatch.setattr(module, "_load_results", lambda _cfg: ["result"])

        results, labels = module._load_results_with_labels(cfg)

        assert results == ["result"]
        assert labels is None

    def test_series_order_reorders_results_and_labels(self, tmp_path, monkeypatch):
        """Draw order is a presentation choice, so it lives in the figure config."""
        from omegaconf import OmegaConf

        module = self._module()
        cfg = OmegaConf.create(
            {
                "simulation_results": [str(tmp_path / f"r{i}.tudat") for i in range(3)],
                "labels": ["a", "b", "c"],
                "series_order": [2, 0, 1],
            }
        )
        monkeypatch.setattr(module, "_load_results", lambda _cfg: ["ra", "rb", "rc"])

        results, labels = module._load_results_with_labels(cfg)

        assert results == ["rc", "ra", "rb"]
        assert labels == ["c", "a", "b"]

    def test_series_order_indexes_the_surviving_series(self, tmp_path, monkeypatch):
        """A figure must not have to know which fits diverged to reorder them."""
        from omegaconf import OmegaConf

        module = self._module()
        cfg = OmegaConf.create(
            {
                "simulation_results": [str(tmp_path / f"r{i}.tudat") for i in range(3)],
                "labels": ["a", "b", "c"],
                "series_order": [1, 0],
            }
        )
        # The middle fit diverged, so only "a" and "c" are drawn; series_order
        # then swaps those two.
        monkeypatch.setattr(module, "_diverged_indices", lambda _paths: {1})
        monkeypatch.setattr(module, "_load_results", lambda _cfg: ["ra", "rc"])

        results, labels = module._load_results_with_labels(cfg)

        assert results == ["rc", "ra"]
        assert labels == ["c", "a"]

    def test_series_order_must_be_a_permutation(self, tmp_path, monkeypatch):
        from omegaconf import OmegaConf

        module = self._module()
        cfg = OmegaConf.create(
            {
                "simulation_results": [str(tmp_path / f"r{i}.tudat") for i in range(3)],
                "series_order": [0, 0, 1],
            }
        )
        monkeypatch.setattr(module, "_load_results", lambda _cfg: ["ra", "rb", "rc"])

        with pytest.raises(ValueError, match="permutation"):
            module._load_results_with_labels(cfg)

    def test_absent_series_order_keeps_the_rule_order(self, tmp_path, monkeypatch):
        from omegaconf import OmegaConf

        module = self._module()
        cfg = OmegaConf.create(
            {
                "simulation_results": [str(tmp_path / f"r{i}.tudat") for i in range(3)],
                "labels": ["a", "b", "c"],
            }
        )
        monkeypatch.setattr(module, "_load_results", lambda _cfg: ["ra", "rb", "rc"])

        results, labels = module._load_results_with_labels(cfg)

        assert results == ["ra", "rb", "rc"]
        assert labels == ["a", "b", "c"]


class TestDivergenceNoticeFigure:
    """A diverged fit still has to produce the PDF its rule declares."""

    @staticmethod
    def _figure_common():
        """Import ``scripts/_figure_common.py`` the way the other tests do."""
        import importlib.util

        scripts = Path(__file__).resolve().parents[1] / "scripts"
        spec = importlib.util.spec_from_file_location(
            "_figure_common", scripts / "_figure_common.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_writes_a_readable_pdf(self, tmp_path, monkeypatch):
        import matplotlib

        matplotlib.use("Agg")

        from omegaconf import OmegaConf

        figure_common = self._figure_common()
        monkeypatch.setattr(figure_common, "output_dir", lambda: str(tmp_path))
        cfg = OmegaConf.create({"output_file": "rsw_correlations.pdf"})
        report = {
            "converged": False,
            "exception": {"type": "RuntimeError", "message": "State vector contains Inf"},
            "solver_log": {"n_iterations": 7, "last_residual": 1.6e13},
        }

        path = figure_common.publish_divergence_notice(cfg, report)

        assert path == tmp_path / "rsw_correlations.pdf"
        assert path.read_bytes().startswith(b"%PDF")
        assert (tmp_path / "rsw_correlations.fig").is_file()


class TestBetweenResultDifferencing:
    """The between-results differencing mode is wired into the plotter registry.

    ``DifferencedDependentVariablesBetweenResults`` reuses the
    ``DifferencedDependentVariables`` class but feeds it one variable from a
    reference result and the same variable from each comparison result.  The
    distinction lives entirely in the dispatch, so these tests pin the registry
    and the set membership that selects the branch.
    """

    @staticmethod
    def _module():
        return TestOverlaySkipsDivergedFits._module()

    def test_plotter_is_registered(self):
        module = self._module()

        assert (
            module.FIGURE_BUILDERS["DifferencedDependentVariablesBetweenResults"]
            is module.DifferencedDependentVariables
        )

    def test_plotter_is_in_the_between_result_set(self):
        module = self._module()

        assert "DifferencedDependentVariablesBetweenResults" in (
            module.BETWEEN_RESULT_DIFFERENCED_PLOTTERS
        )

    def test_plotter_is_not_in_the_within_result_set(self):
        """The two modes must not overlap, or the dispatch order would decide."""
        module = self._module()

        assert "DifferencedDependentVariablesBetweenResults" not in (module.DIFFERENCED_PLOTTERS)
        assert "DifferencedDependentVariablesBetweenResults" not in (
            module.PER_RESULT_DIFFERENCED_PLOTTERS
        )

    def test_plotter_is_treated_as_a_single_result_plotter(self):
        """It reads ``simulation_result``, so a diverged reference is a notice."""
        module = self._module()

        assert "DifferencedDependentVariablesBetweenResults" in module.SINGLE_RESULT_PLOTTERS


class TestMultiArchiveFormalErrors:
    @staticmethod
    def _module():
        return TestOverlaySkipsDivergedFits._module()

    @staticmethod
    def _archive(path, value):
        import numpy as np

        np.savez(
            path,
            epochs=np.array([value]),
            formal_errors_rsw=np.full((1, 3), value),
        )

    def test_loads_archives_and_reorders_labels(self, tmp_path):
        from omegaconf import OmegaConf

        module = self._module()
        paths = [tmp_path / f"{index}.npz" for index in range(3)]
        for index, path in enumerate(paths):
            self._archive(path, index)
        cfg = OmegaConf.create(
            {
                "formal_errors": [str(path) for path in paths],
                "labels": ["a", "b", "c"],
                "series_order": [2, 0, 1],
            }
        )

        archives, labels = module._load_formal_errors_multi(cfg)

        assert [archive["epochs"][0] for archive in archives] == [2, 0, 1]
        assert labels == ["c", "a", "b"]

    def test_skips_diverged_archives_and_filters_labels(self, tmp_path, monkeypatch):
        from omegaconf import OmegaConf

        module = self._module()
        paths = [tmp_path / f"{index}.npz" for index in range(3)]
        self._archive(paths[0], 0)
        self._archive(paths[2], 2)
        monkeypatch.setattr(module, "_diverged_indices", lambda _paths: {1})
        cfg = OmegaConf.create(
            {
                "formal_errors": [str(path) for path in paths],
                "labels": ["a", "b", "c"],
                "series_order": [1, 0],
            }
        )

        archives, labels = module._load_formal_errors_multi(cfg)

        assert [archive["epochs"][0] for archive in archives] == [2, 0]
        assert labels == ["c", "a"]

    def test_rejects_empty_or_all_diverged_archives(self, tmp_path, monkeypatch):
        from omegaconf import OmegaConf

        module = self._module()
        with pytest.raises(ValueError, match="empty"):
            module._load_formal_errors_multi(OmegaConf.create({"formal_errors": []}))

        path = tmp_path / "diverged.npz"
        cfg = OmegaConf.create({"formal_errors": [str(path)]})
        monkeypatch.setattr(module, "_diverged_indices", lambda _paths: {0})
        with pytest.raises(ValueError, match="Every fit"):
            module._load_formal_errors_multi(cfg)

    def test_registers_the_multi_array_plotter(self):
        module = self._module()

        assert (
            module.FIGURE_BUILDERS["PropagatedFormalErrorsRSWComparison"]
            is module.PropagatedFormalErrorsRSWComparison
        )
        assert "PropagatedFormalErrorsRSWComparison" in module.MULTI_ARRAY_PLOTTERS
