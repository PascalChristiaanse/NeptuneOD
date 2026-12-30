"""Pipeline stage: draw one propagation figure from a saved simulation result.

Loads a serialized :class:`~tudatpy.dynamics.propagation.SimulationResults` and
draws exactly one figure from it.  No propagation is re-run; the state history
and dependent-variable history are read straight off the artifact.

Runnable standalone, against the toy default config::

    python scripts/plot_simulation_figure.py

or naming the figure and the artifact it should read::

    python scripts/plot_simulation_figure.py \\
        --config-name figures/trajectory_3d \\
        hydra.run.dir=results/<stage> \\
        simulation_result=results/<stage>/propagation_result.tudat

Each figure config under ``conf/figures/`` is a Hydra root config: everything the
figure needs (plotter, styling, artifact paths) lives in that one file, and its
stem is the figure's name.

The figure is written to ``<hydra.run.dir>/<output_file stem>.pdf`` plus a
``.fig`` pickle for interactive inspection.  The rule passes ``output_file`` as
a Hydra override, so the rule's declared output and the file the plotter writes
cannot drift apart; a standalone run falls back to the config's stem.

Dependent-variable figures
--------------------------
``dependent_variable`` and ``rsw_distance`` plot one dependent variable from the
result.  Which one is selected by ``dependent_variable_index`` in the figure
config: an index into the result's ``ordered_dependent_variable_settings`` (the
same order the propagation saved them in).  This keeps the script free of any
hard-coded body names.

``differenced_dependent_variables`` plots the difference between two dependent
variables of the *same* result: ``dependent_variable_index`` is the reference
and ``comparison_dependent_variable_index`` the subtrahend.  That is how the
propagated Triton state is differenced against the SPICE ephemeris without a
second propagation.

SPICE kernels
-------------
The plotters read the saved histories as flat arrays, so they no longer build a
system of bodies to resolve a variable's shape.  The kernels named by
``cfg.kernels`` are still furnished before drawing, because a figure config may
name a kernel-dependent option and loading is cheap and idempotent.

Plotter selection
-----------------
Each figure config names its plotter class with a ``plotter`` key (e.g.
``plotter: "StateHistory3D"``).  The registry maps that class name to the class,
so one config file per figure instance can share a single plotter.

Array figures
-------------
``propagated_formal_errors_cartesian``, ``propagated_formal_errors_rsw`` and
``rsw_distance_with_uncertainty`` are fed pre-computed arrays rather than a
result object, because the arrays come from a covariance propagation.  They read
an ``.npz`` archive named by ``cfg.formal_errors`` (written by the estimation
stage) with the keys ``epochs``, ``formal_errors``, ``formal_errors_rsw``,
``rsw_components`` and ``rsw_sigma``.

``propagated_formal_errors_rsw_comparison`` is the multi-archive form: it reads
a *list* of archives from ``cfg.formal_errors`` and overlays one curve per
archive in each RSW panel, which is how several fits' formal errors are compared
on one figure.  ``true_to_formal_error_ratio_comparison`` reads the same list and
overlays the true-to-formal ratio instead, which is how several fits' agreement
with their own uncertainty budget is compared.  Archives whose fit diverged are
dropped, together with their labels, because a diverged fit has no covariance to
propagate.
"""

import logging
from pathlib import Path

import hydra
import numpy as np
from _figure_common import (
    apply_figure_style,
    figure_name,
    output_dir,
    publish_divergence_notice,
    resolve_builder,
    select_matplotlib_backend,
    show_or_serve,
)
from omegaconf import DictConfig
from tudatpy.dynamics import propagation as prop

from orbitdet.data.kernel import KernelManager
from orbitdet.estimation import read_divergence_report
from orbitdet.reproducibility import enforce_initialization, initialize
from orbitdet.utility import load_tudat_object
from orbitdet.visualization import (
    DependentVariable,
    DifferencedDependentVariables,
    DifferencedDependentVariablesPerResult,
    PropagatedFormalErrorsCartesian,
    PropagatedFormalErrorsRSW,
    PropagatedFormalErrorsRSWComparison,
    RSWDistance,
    RSWDistanceComparison,
    RSWDistanceDifference,
    RSWDistanceWithUncertainty,
    StateHistory3D,
    TrueToFormalErrorRatio,
    TrueToFormalErrorRatioComparison,
)

logger = logging.getLogger(__name__)


#: Every simulation plotter this script can draw, keyed by the class name a
#: figure config declares with its ``plotter`` key.  ``result`` plotters take
#: ``(figure_cfg, result)``; ``array`` plotters take ``(figure_cfg, epochs, ...)``
#: and are fed from the ``.npz`` archive.
FIGURE_BUILDERS = {
    "StateHistory3D": StateHistory3D,
    "DependentVariable": DependentVariable,
    "DifferencedDependentVariables": DifferencedDependentVariables,
    "DifferencedDependentVariablesPerResult": DifferencedDependentVariablesPerResult,
    "DifferencedDependentVariablesBetweenResults": DifferencedDependentVariables,
    "RSWDistance": RSWDistance,
    "RSWDistanceComparison": RSWDistanceComparison,
    "RSWDistanceDifference": RSWDistanceDifference,
    "PropagatedFormalErrorsCartesian": PropagatedFormalErrorsCartesian,
    "PropagatedFormalErrorsRSW": PropagatedFormalErrorsRSW,
    "PropagatedFormalErrorsRSWComparison": PropagatedFormalErrorsRSWComparison,
    "RSWDistanceWithUncertainty": RSWDistanceWithUncertainty,
    "TrueToFormalErrorRatio": TrueToFormalErrorRatio,
    "TrueToFormalErrorRatioComparison": TrueToFormalErrorRatioComparison,
}

#: Plotters that read the ``.npz`` archive instead of the simulation result.
ARRAY_PLOTTERS = {
    "PropagatedFormalErrorsCartesian",
    "PropagatedFormalErrorsRSW",
    "RSWDistanceWithUncertainty",
    "TrueToFormalErrorRatio",
}

#: Array plotters that overlay several ``.npz`` archives, read from
#: ``cfg.formal_errors``.  Each archive is one fit's propagated covariance, so
#: the overlay compares the formal errors of several fits on one figure.
MULTI_ARRAY_PLOTTERS = {
    "PropagatedFormalErrorsRSWComparison",
    "TrueToFormalErrorRatioComparison",
}

#: Plotters that plot a single dependent variable selected by index.
DEPENDENT_VARIABLE_PLOTTERS = {"DependentVariable", "RSWDistance"}

#: Plotters that difference two dependent variables of the same result.
DIFFERENCED_PLOTTERS = {"DifferencedDependentVariables"}

#: Plotters that overlay several results, read from ``cfg.simulation_results``.
MULTI_RESULT_PLOTTERS = {"RSWDistanceComparison"}

#: Plotters that difference two dependent variables inside each result and
#: overlay the results.  The indices come from the figure config, so no
#: dependent variable is selected here.
PER_RESULT_DIFFERENCED_PLOTTERS = {"DifferencedDependentVariablesPerResult"}

#: Plotters that subtract comparison results from a reference result.  The
#: reference is ``cfg.simulation_result``; the comparisons are
#: ``cfg.simulation_results``.
DIFFERENCE_PLOTTERS = {"RSWDistanceDifference"}

#: Plotters that difference the *same* dependent variable between a reference
#: result and one or more comparison results.  Where
#: ``DifferencedDependentVariablesPerResult`` differences two variables inside
#: each result, this differences one variable across results: the reference is
#: ``cfg.simulation_result``, the comparisons are ``cfg.simulation_results``,
#: and ``dependent_variable_index`` selects the variable in both.
BETWEEN_RESULT_DIFFERENCED_PLOTTERS = {"DifferencedDependentVariablesBetweenResults"}

#: Plotters that read the single result named by ``cfg.simulation_result``.
#: Only these can be replaced by a divergence notice: the overlay plotters read
#: ``cfg.simulation_results`` and drop the diverged fits from the overlay
#: instead, because the remaining fits are still worth drawing.
SINGLE_RESULT_PLOTTERS = (
    DEPENDENT_VARIABLE_PLOTTERS
    | DIFFERENCED_PLOTTERS
    | DIFFERENCE_PLOTTERS
    | BETWEEN_RESULT_DIFFERENCED_PLOTTERS
    | {"StateHistory3D"}
)


def _load_result(cfg: DictConfig) -> prop.SimulationResults:
    """Load the serialized simulation result named by ``cfg.simulation_result``.

    The propagation stage saves a :class:`SingleArcSimulationResults`, which is
    a subclass of :class:`SimulationResults`.  TudatPy's ``load_from_binary``
    checks the concrete type, so the subclass must be named explicitly.
    """
    path = cfg.simulation_result
    logger.info("Loading simulation result from %s", path)
    try:
        return load_tudat_object(prop.SingleArcSimulationResults, path)
    except RuntimeError:
        res = load_tudat_object(prop.SingleArcVariationalSimulationResults, path)
        return res.dynamics_results


def _diverged_indices(paths: list[str]) -> set[int]:
    """Return the positions of *paths* whose fit diverged.

    A diverged fit leaves a sidecar instead of an artifact, so its ``.tudat``
    path is only a zero-byte placeholder and cannot be loaded.  Overlaying
    several fits therefore has to drop the diverged ones rather than fail.
    """
    return {
        index
        for index, path in enumerate(paths)
        if read_divergence_report(Path(str(path)).parent) is not None
    }


def _load_results(cfg: DictConfig) -> list[prop.SimulationResults]:
    """Load every result named by ``cfg.simulation_results``, in order.

    Fits that diverged are skipped: they have no trajectory to overlay.  Use
    :func:`_diverged_indices` to drop the matching labels.
    """
    paths = list(cfg.simulation_results)
    if not paths:
        raise ValueError("cfg.simulation_results is empty; nothing to overlay.")
    diverged = _diverged_indices(paths)
    if diverged:
        logger.warning(
            "Skipping %d diverged fit(s) with no trajectory: %s",
            len(diverged),
            ", ".join(str(paths[index]) for index in sorted(diverged)),
        )
    results = []
    for index, path in enumerate(paths):
        if index in diverged:
            continue
        logger.info("Loading simulation result from %s", path)
        try:
            results.append(load_tudat_object(prop.SingleArcSimulationResults, path))
        except RuntimeError:
            res = load_tudat_object(prop.SingleArcVariationalSimulationResults, path)

            results.append(res.dynamics_results)
    if not results:
        raise ValueError("Every fit named by cfg.simulation_results diverged; nothing to overlay.")
    return results


def _series_order(cfg: DictConfig, n_series: int) -> list[int]:
    """Return the draw order for the overlaid series.

    The rule passes the results in ``VARIANTS`` order, which is the order the
    models were built in, not the order that reads best.  ``series_order`` in
    the figure config reorders them for drawing only: it lists the *original*
    indices in the order they should be drawn, so the workflow stays the single
    source of truth for which variants exist and the figure decides how to
    present them.

    Reordering matters because the styling channels are positional: colour,
    dash pattern and width are all cycled in draw order.  Grouping the models
    that share a gravity field next to each other is what keeps their colours
    from colliding by coincidence.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block.
    n_series : int
        Number of series that will actually be drawn.

    Returns
    -------
    list[int]
        Original indices, in draw order.

    Raises
    ------
    ValueError
        If ``series_order`` is not a permutation of ``range(n_series)``.
    """
    order = cfg.get("series_order")
    if order is None:
        return list(range(n_series))

    order = [int(index) for index in order]
    if sorted(order) != list(range(n_series)):
        raise ValueError(f"series_order must be a permutation of 0..{n_series - 1}, got {order}.")
    return order


def _load_results_with_labels(
    cfg: DictConfig,
) -> tuple[list[prop.SimulationResults], list[str] | None]:
    """Load the overlaid results and the labels that still apply to them.

    A diverged fit has no trajectory, so it is dropped from the overlay - and
    its label has to be dropped with it, or every curve after it would be
    mislabelled.  The labels are positional, so they are filtered by the same
    indices as the results.

    ``series_order`` is applied last, so it indexes the surviving series: a
    figure that reorders its curves does not have to know which fits diverged.
    """
    paths = [str(path) for path in cfg.simulation_results]
    diverged = _diverged_indices(paths)
    results = _load_results(cfg)

    labels = cfg.get("labels")
    if labels is not None:
        labels = list(labels)
        if len(labels) == len(paths):
            labels = [label for index, label in enumerate(labels) if index not in diverged]
        # A mismatch is the rule's bug, not the fit's; keep the labels as given
        # so the error surfaces rather than being silently truncated.

    order = _series_order(cfg, len(results))
    results = [results[index] for index in order]
    if labels is not None and len(labels) == len(order):
        labels = [labels[index] for index in order]
    return results, labels


def _furnish_kernels(cfg: DictConfig) -> None:
    """Furnish the SPICE kernels named by ``cfg.kernels``.

    The plotters read the saved histories as flat arrays, so they no longer
    build a system of bodies to resolve a variable's shape.  Furnishing is kept
    because a figure config may name a kernel-dependent option, and loading is
    cheap and idempotent.
    """
    logger.info("Furnishing SPICE kernels...")
    km: KernelManager = KernelManager(cfg)
    km.download_all_kernels()
    km.furnish()


def _load_formal_errors(cfg: DictConfig) -> dict:
    """Load the ``.npz`` archive of pre-computed formal errors."""
    path = cfg.formal_errors
    logger.info("Loading formal errors from %s", path)
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def _load_formal_errors_multi(cfg: DictConfig) -> tuple[list[dict], list[str] | None]:
    """Load every ``.npz`` archive named by ``cfg.formal_errors``, in order.

    The multi-archive counterpart of :func:`_load_formal_errors`.  A fit that
    diverged has no covariance to propagate, so its archive is only a zero-byte
    placeholder and cannot be loaded; those are dropped, and their labels with
    them, exactly as :func:`_load_results_with_labels` does for trajectories.

    ``series_order`` is applied last, so it indexes the surviving archives: a
    figure that reorders its curves does not have to know which fits diverged.
    """
    paths = [str(path) for path in cfg.formal_errors]
    if not paths:
        raise ValueError("cfg.formal_errors is empty; nothing to overlay.")

    diverged = _diverged_indices(paths)
    if diverged:
        logger.warning(
            "Skipping %d diverged fit(s) with no propagated covariance: %s",
            len(diverged),
            ", ".join(paths[index] for index in sorted(diverged)),
        )

    archives = []
    for index, path in enumerate(paths):
        if index in diverged:
            continue
        logger.info("Loading formal errors from %s", path)
        with np.load(path) as archive:
            archives.append({key: archive[key] for key in archive.files})
    if not archives:
        raise ValueError(
            "Every fit named by cfg.formal_errors diverged; nothing to overlay."
        )

    labels = cfg.get("labels")
    if labels is not None:
        labels = list(labels)
        if len(labels) == len(paths):
            labels = [label for index, label in enumerate(labels) if index not in diverged]
        # A mismatch is the rule's bug, not the fit's; keep the labels as given
        # so the error surfaces rather than being silently truncated.

    order = _series_order(cfg, len(archives))
    archives = [archives[index] for index in order]
    if labels is not None and len(labels) == len(order):
        labels = [labels[index] for index in order]
    return archives, labels


def _select_dependent_variable(result: prop.SimulationResults, index: int):
    """Return the dependent-variable settings at ``index`` in the saved order."""
    settings = list(result.ordered_dependent_variable_settings.values())
    if not 0 <= index < len(settings):
        raise IndexError(
            f"dependent_variable_index={index} is out of range; the result saved "
            f"{len(settings)} dependent variable(s)."
        )
    return settings[index]


def _build_array_figure(plotter_name: str, figure_cfg: DictConfig, arrays: dict):
    """Construct an array-driven plotter from the ``.npz`` archive."""
    epochs = arrays["epochs"]
    if plotter_name == "PropagatedFormalErrorsCartesian":
        return PropagatedFormalErrorsCartesian(figure_cfg, epochs, arrays["formal_errors"])
    if plotter_name == "PropagatedFormalErrorsRSW":
        return PropagatedFormalErrorsRSW(figure_cfg, epochs, arrays["formal_errors_rsw"])
    if plotter_name == "RSWDistanceWithUncertainty":
        return RSWDistanceWithUncertainty(
            figure_cfg, epochs, arrays["rsw_components"], arrays["rsw_sigma"]
        )
    if plotter_name == "TrueToFormalErrorRatio":
        return TrueToFormalErrorRatio(
            figure_cfg, epochs, arrays["rsw_components"], arrays["rsw_sigma"]
        )
    raise ValueError(f"'{plotter_name}' is not an array plotter.")


def _build_multi_array_figure(
    plotter_name: str,
    figure_cfg: DictConfig,
    archives: list[dict],
    labels: list[str] | None,
):
    """Construct an array plotter that overlays several ``.npz`` archives."""
    if plotter_name == "PropagatedFormalErrorsRSWComparison":
        return PropagatedFormalErrorsRSWComparison(
            figure_cfg,
            [archive["epochs"] for archive in archives],
            [archive["formal_errors_rsw"] for archive in archives],
            labels,
        )
    if plotter_name == "TrueToFormalErrorRatioComparison":
        return TrueToFormalErrorRatioComparison(
            figure_cfg,
            [archive["epochs"] for archive in archives],
            [archive["rsw_components"] for archive in archives],
            [archive["rsw_sigma"] for archive in archives],
            labels,
        )
    raise ValueError(f"'{plotter_name}' is not a multi-archive array plotter.")


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="figures/trajectory_3d",
)
@enforce_initialization
def main(cfg: DictConfig):
    select_matplotlib_backend()

    # The figure's own config is the run config, so its keys are already at the
    # top level.  The name is the stem of the config file the rule selected.
    name = figure_name()
    figure_cfg = cfg
    builder = resolve_builder(FIGURE_BUILDERS, figure_cfg)
    plotter_name = figure_cfg.plotter

    # The journal style must be applied before any figure is built, so it runs
    # once the figure's own config (which may name a style) is merged in.
    apply_figure_style(cfg, figure_cfg)

    # ``initialize`` writes the run metadata and freezes the config, so it runs
    # after the figure config has been merged in.
    initialize(cfg)

    _furnish_kernels(cfg)

    # A diverged fit leaves no trajectory, only a sidecar saying so.  A figure
    # that reads one result cannot be drawn at all, so a placeholder carrying
    # the reason is written instead of failing the stage.  An overlay drops the
    # diverged fits and draws the rest, which is handled in _load_results.
    if plotter_name in SINGLE_RESULT_PLOTTERS:
        single = cfg.get("simulation_result")
        if single is not None:
            report = read_divergence_report(Path(str(single)).parent)
            if report is not None:
                publish_divergence_notice(cfg, report)
                return

    logger.info("Plotting figure '%s'...", name)
    if plotter_name in MULTI_ARRAY_PLOTTERS:
        # Several covariance archives overlaid on one figure.  The labels come
        # from the figure config so the rule stays free of scheme names.
        archives, labels = _load_formal_errors_multi(cfg)
        _build_multi_array_figure(plotter_name, figure_cfg, archives, labels).plot()
    elif plotter_name in ARRAY_PLOTTERS:
        arrays = _load_formal_errors(cfg)
        _build_array_figure(plotter_name, figure_cfg, arrays).plot()
    elif plotter_name in PER_RESULT_DIFFERENCED_PLOTTERS:
        # Two dependent variables differenced inside every result, then the
        # results overlaid.  The indices live in the figure config, so nothing
        # is selected here.
        results, labels = _load_results_with_labels(cfg)
        builder(figure_cfg, results, labels).plot()
    elif plotter_name in MULTI_RESULT_PLOTTERS:
        # Several results overlaid on one figure.  The labels come from the
        # figure config so the rule stays free of model names.
        results, labels = _load_results_with_labels(cfg)
        index = int(figure_cfg.get("dependent_variable_index", 0))
        dependent_variable = _select_dependent_variable(results[0], index)
        builder(figure_cfg, results, dependent_variable, labels).plot()
    elif plotter_name in DIFFERENCE_PLOTTERS:
        # One reference result minus one or more comparison results.  The
        # reference is ``simulation_result``; the comparisons are
        # ``simulation_results``.
        reference = _load_result(cfg)
        comparisons, labels = _load_results_with_labels(cfg)
        index = int(figure_cfg.get("dependent_variable_index", 0))
        dependent_variable = _select_dependent_variable(reference, index)
        builder(
            figure_cfg,
            reference,
            comparisons,
            dependent_variable,
            labels,
        ).plot()
    elif plotter_name in BETWEEN_RESULT_DIFFERENCED_PLOTTERS:
        # The same dependent variable differenced across results: the reference
        # is ``simulation_result``, the comparisons are ``simulation_results``.
        # ``comparison_dependent_variable_index`` defaults to
        # ``dependent_variable_index``, because the point is to compare one
        # variable between results rather than two variables within one.
        reference = _load_result(cfg)
        comparisons, labels = _load_results_with_labels(cfg)
        reference_index = int(figure_cfg.get("dependent_variable_index", 0))
        comparison_index = int(
            figure_cfg.get("comparison_dependent_variable_index", reference_index)
        )
        reference_dv = _select_dependent_variable(reference, reference_index)
        comparison_dvs = [
            _select_dependent_variable(result, comparison_index) for result in comparisons
        ]
        builder(
            figure_cfg,
            reference,
            comparisons,
            reference_dv,
            comparison_dvs,
            labels,
        ).plot()
    else:
        result = _load_result(cfg)
        if plotter_name in DEPENDENT_VARIABLE_PLOTTERS:
            index = int(figure_cfg.get("dependent_variable_index", 0))
            dependent_variable = _select_dependent_variable(result, index)
            builder(figure_cfg, result, dependent_variable).plot()
        elif plotter_name in DIFFERENCED_PLOTTERS:
            # Both variables come from the same result: the reference is one
            # saved dependent variable, the comparison is another.  This is how
            # the propagated Triton state is differenced against the SPICE
            # ephemeris without a second propagation.
            reference_index = int(figure_cfg.get("dependent_variable_index", 0))
            comparison_index = int(figure_cfg.get("comparison_dependent_variable_index", 1))
            reference_dv = _select_dependent_variable(result, reference_index)
            comparison_dv = _select_dependent_variable(result, comparison_index)
            builder(
                figure_cfg,
                result,
                [result],
                reference_dv,
                [comparison_dv],
            ).plot()
        else:
            builder(figure_cfg, result).plot()
    logger.info("Figure '%s' written to %s", name, output_dir())

    show_or_serve(cfg)


if __name__ == "__main__":
    main()
