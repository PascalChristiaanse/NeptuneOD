"""Pipeline stage: draw one residual figure from a saved observation collection.

This is the cheap half of the pipeline.  It loads the artifacts a previous stage
wrote, rebuilds the analysis access layer, and draws exactly one figure.  No
propagation, no residual computation, no SPICE beyond what the observation
models need to be rebuilt.

Runnable in two ways:

* standalone, with the default figure::

      python scripts/plot_residuals_figure.py

* naming the figure and the artifacts to read::

      python scripts/plot_residuals_figure.py \\
          --config-name figures/prefit_residuals_spice \\
          observations=results/prefit_residuals/observations.tudat \\
          standard_frame=results/prefit_residuals/standard_frame.parquet

Each figure config under ``conf/figures/`` is a Hydra root config, so selecting
it with ``--config-name`` is all a rule has to do; the artifacts default to the
toy stage and are overridden with the rule's inputs.

The figure is written to ``<hydra.run.dir>/<figure name>.pdf`` plus a ``.fig``
pickle for interactive inspection, matching every other plotter in the project.

Why one figure per process
--------------------------
Splitting the figures into separate rules means editing a title, a colour map or
a legend position re-runs one cheap job instead of the whole generation stage.
The cost is that each figure pays for loading the collection and rebuilding the
access layer, which is milliseconds against a propagation that takes minutes.

Why a registry
--------------
Each figure config names its plotter class with a ``plotter`` key (e.g.
``plotter: "Residuals"``).  The registry maps that class name to the class, so
one config file per figure instance (``prefit_residuals_spice``,
``postfit_residuals``, ...) can share a single plotter without a hand-maintained
name -> class table.  Every residual plotter shares the same
``(figure_cfg, access)`` constructor.  The estimation and simulation families
live in their own scripts (``plot_estimation_figure.py`` and
``plot_simulation_figure.py``) because they load different artifacts.
"""

import logging

import hydra
import numpy as np
import pandas as pd
from _figure_common import (
    apply_figure_style,
    figure_name,
    output_dir,
    resolve_builder,
    select_matplotlib_backend,
    show_or_serve,
)
from omegaconf import DictConfig
from tudatpy.estimation import observations as obs

from orbitdet.analysis.access import ObservationAccess
from orbitdet.reproducibility import enforce_initialization, initialize
from orbitdet.utility import load_tudat_object
from orbitdet.visualization import (
    AssignedSigmaComparison,
    GaiaTransitErrorComponents,
    MahalanobisResiduals,
    MahalanobisResidualsComparison,
    NormalizedResiduals,
    NormalizedResidualsByCluster,
    NormalizedResidualScan,
    NormalizedResidualsComparison,
    ResidualDensity,
    ResidualHistogram,
    ResidualOutlierRejection,
    ResidualQQ,
    Residuals,
    ResidualsAnnualPhase,
    ResidualScanHistogram,
    ResidualScatter,
    ResidualsPSD,
    ResidualsScan,
    SymmetricWhitenedResiduals,
    TransitMeanAutocorrelation,
    TransitMeanMagnitudeCorrelation,
    TransitMeanPeriodogram,
    TransitMeanSemivariogram,
    TransitMeanSineScan,
    WhitenedResidualScatter,
    WhitenedResidualScatterComparison,
)

logger = logging.getLogger(__name__)

#: Decimal places the weights-report join rounds epochs to.  The report is a CSV,
#: which does not round-trip the epoch to full precision, so an exact match
#: silently drops rows.  A millisecond is far below any real observation cadence
#: and far above the CSV's error.
_EPOCH_KEY_DECIMALS = 3


#: Every residual plotter this script can draw, keyed by the class name a figure
#: config declares with its ``plotter`` key.  Each class takes
#: ``(figure_cfg, access)`` - the figure's own config block and the analysis
#: access layer - and its ``.plot()`` publishes the figure.
FIGURE_BUILDERS = {
    "Residuals": Residuals,
    "ResidualsAnnualPhase": ResidualsAnnualPhase,
    "ResidualsScan": ResidualsScan,
    "NormalizedResiduals": NormalizedResiduals,
    "NormalizedResidualsByCluster": NormalizedResidualsByCluster,
    "NormalizedResidualsComparison": NormalizedResidualsComparison,
    "AssignedSigmaComparison": AssignedSigmaComparison,
    "NormalizedResidualScan": NormalizedResidualScan,
    "ResidualScatter": ResidualScatter,
    "ResidualDensity": ResidualDensity,
    "ResidualHistogram": ResidualHistogram,
    "ResidualOutlierRejection": ResidualOutlierRejection,
    "ResidualScanHistogram": ResidualScanHistogram,
    "ResidualQQ": ResidualQQ,
    "ResidualsPSD": ResidualsPSD,
    "WhitenedResidualScatter": WhitenedResidualScatter,
    "WhitenedResidualScatterComparison": WhitenedResidualScatterComparison,
    "SymmetricWhitenedResiduals": SymmetricWhitenedResiduals,
    "MahalanobisResiduals": MahalanobisResiduals,
    "MahalanobisResidualsComparison": MahalanobisResidualsComparison,
    "GaiaTransitErrorComponents": GaiaTransitErrorComponents,
    "TransitMeanAutocorrelation": TransitMeanAutocorrelation,
    "TransitMeanSemivariogram": TransitMeanSemivariogram,
    "TransitMeanSineScan": TransitMeanSineScan,
    "TransitMeanPeriodogram": TransitMeanPeriodogram,
    "TransitMeanMagnitudeCorrelation": TransitMeanMagnitudeCorrelation,
}

#: Plotters that overlay several fits.  They take a list of access layers and the
#: labels to draw them with, instead of a single access layer.
MULTI_ACCESS_PLOTTERS = {
    "NormalizedResidualsComparison",
    "MahalanobisResidualsComparison",
    "AssignedSigmaComparison",
    "WhitenedResidualScatterComparison",
}


def _load_access(cfg: DictConfig) -> ObservationAccess:
    """Rebuild the analysis access layer from the artifacts on disk.

    The collection carries the residuals; the standard frame carries the
    provenance columns and the ``observation_set_index`` link between them.
    Rebuilding the access layer from these two files is what lets a figure rule
    run without repeating the generation stage.

    A figure that needs the *rejected* rows names a second collection with
    ``filtered_observations``.  ``cfg.observations`` must then be the collection
    saved *with* its pre-fit residuals (before rejection), because a filtered
    collection no longer holds the rejected observations and so cannot supply
    their residuals.  The rejected flag is recovered by diffing the two.

    A figure that plots the *post-fit* residuals names the estimation output with
    ``estimation_output``.  The estimator's residuals are only in that artifact,
    so they are written back onto the collection before the access layer is
    built; without it the figure would draw the pre-fit residuals instead.

    A figure that groups by the weighting strategy's clustering names the weights
    report with ``weights_report``.  Its cluster columns are joined onto the
    standard frame here, because the access layer has no way to know them.
    """
    observations_path = cfg.observations
    standard_frame_path = cfg.standard_frame

    logger.info("Loading observation collection from %s", observations_path)
    collection = load_tudat_object(obs.ObservationCollection, observations_path)

    logger.info("Loading standard frame from %s", standard_frame_path)
    standard_frame = pd.read_parquet(standard_frame_path)

    estimation_output_path = cfg.get("estimation_output")
    if estimation_output_path is not None:
        _write_post_fit_residuals(collection, estimation_output_path)

    weights_report_path = cfg.get("weights_report")
    if weights_report_path is not None:
        standard_frame = _with_weight_clusters(standard_frame, weights_report_path)

    access = ObservationAccess.build(collection, standard_frame)

    filtered_path = cfg.get("filtered_observations")
    if filtered_path is not None:
        logger.info("Loading filtered observation collection from %s", filtered_path)
        filtered_collection = load_tudat_object(obs.ObservationCollection, filtered_path)
        filtered_access = ObservationAccess.build(filtered_collection, standard_frame)
        access.mark_rejected_against(filtered_access)
        logger.info(
            "Marked %d observation(s) as rejected.",
            int(access.frame["rejected"].sum()),
        )

    return access


def _load_accesses(cfg: DictConfig) -> list[ObservationAccess]:
    """Rebuild one access layer per fit named by ``cfg.collections``.

    A comparison figure overlays several fits, each of which rejected a different
    set of rows and so has its own filtered collection.  ``cfg.collections`` is a
    label -> path mapping; the labels become the legend entries.

    A figure that plots the *post-fit* residuals also names
    ``cfg.estimation_outputs``, a label -> path mapping in the same order, and the
    estimator's residuals are written back onto each collection.  A figure that
    plots the weights the fit was given needs the collections alone.
    """
    collections = cfg.get("collections")
    if not collections:
        raise ValueError("A comparison figure needs 'collections', a label -> path mapping.")
    outputs = cfg.get("estimation_outputs")
    if outputs and list(outputs) != list(collections):
        raise ValueError(
            f"'estimation_outputs' and 'collections' must share their labels and "
            f"order, got {list(outputs)} and {list(collections)}."
        )

    standard_frame = pd.read_parquet(cfg.standard_frame)
    accesses = []
    for label in collections:
        logger.info("Loading fit '%s' from %s", label, collections[label])
        collection = load_tudat_object(obs.ObservationCollection, collections[label])
        if outputs:
            _write_post_fit_residuals(collection, outputs[label])
        accesses.append(ObservationAccess.build(collection, standard_frame))
    return accesses


def _write_post_fit_residuals(collection, estimation_output_path) -> None:
    """Write the estimator's final residuals back onto *collection*.

    ``final_residuals`` is one flat vector in the estimator's observation order,
    two scalars per observation.  The sets are visited in that same order, so the
    vector is consumed positionally.
    """
    from tudatpy.estimation import estimation_analysis as est_an

    logger.info("Loading estimation output from %s", estimation_output_path)
    output = load_tudat_object(est_an.EstimationOutput, estimation_output_path)
    residuals = np.asarray(output.final_residuals, dtype=float).ravel()

    position = 0
    for observation_set in collection.get_single_observation_sets():
        n_observables = observation_set.number_of_observables
        block = residuals[position : position + 2 * n_observables]
        if block.size != 2 * n_observables:
            raise ValueError(
                f"final_residuals has {residuals.size} scalars, which does not cover "
                f"every observation set: set at position {position} needs "
                f"{2 * n_observables}."
            )
        observation_set.set_residuals(block.reshape(n_observables, 2))
        position += 2 * n_observables


def _with_weight_clusters(standard_frame: pd.DataFrame, weights_report_path) -> pd.DataFrame:
    """Join the weighting report's cluster columns onto the standard frame.

    The report carries one row per observation, keyed on ``dataset_id`` and
    ``time``.  ``set_id`` is *not* a usable key: it holds the observatory code, so
    several datasets share it and the join would inflate the frame.

    The epochs are matched on a rounded key rather than exactly.  The report is
    written as CSV, which does not round-trip the epoch to full precision, so an
    exact match silently drops rows.  A microsecond is far below any real
    observation cadence and far above the CSV's error.

    A strategy that reports no cluster identifier (``id`` weights one sigma per
    file) falls back to the dataset, which is the unit it actually partitions on.
    The parent falls back the same way, so the figure always has a grouping key.
    """
    logger.info("Loading weights report from %s", weights_report_path)
    report = pd.read_csv(weights_report_path)

    cluster = report["cluster_id"].fillna("").astype(str)
    parent = report["parent_id"].fillna("").astype(str)
    report = report.assign(
        weight_cluster=cluster.where(cluster != "", report["dataset_id"].astype(str)),
        weight_parent=parent.where(parent != "", report["dataset_id"].astype(str)),
        epoch_key=report["time"].round(_EPOCH_KEY_DECIMALS),
    )
    # Two observations of one dataset can share an epoch.  They always share a
    # cluster and a weight, so keeping one is enough for the join.
    report = report.drop_duplicates(["dataset_id", "epoch_key"])

    joined = standard_frame.assign(
        epoch_key=standard_frame["epoch_tdb"].round(_EPOCH_KEY_DECIMALS)
    ).merge(
        report[["dataset_id", "epoch_key", "weight_cluster", "weight_parent"]],
        left_on=["source_set_id", "epoch_key"],
        right_on=["dataset_id", "epoch_key"],
        how="left",
    )
    if len(joined) != len(standard_frame):
        raise ValueError(
            f"Joining the weights report inflated the standard frame from "
            f"{len(standard_frame)} to {len(joined)} rows; the join key is not unique."
        )

    unmatched = int(joined["weight_cluster"].isna().sum())
    if unmatched:
        logger.warning(
            "%d of %d observation(s) have no cluster in the weights report.",
            unmatched,
            len(joined),
        )

    return joined.drop(columns=["dataset_id", "epoch_key"])


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="figures/prefit_residuals_spice",
)
@enforce_initialization
def main(cfg: DictConfig):
    select_matplotlib_backend()

    # The figure's own config is the run config, so its keys are already at the
    # top level.  The name is the stem of the config file the rule selected.
    name = figure_name()
    figure_cfg = cfg
    builder = resolve_builder(FIGURE_BUILDERS, figure_cfg)

    # The journal style must be applied before any figure is built, so it runs
    # once the figure's own config (which may name a style) is merged in.
    apply_figure_style(cfg, figure_cfg)

    # ``initialize`` writes the run metadata and freezes the config, so it runs
    # after the figure config has been merged in.
    initialize(cfg)

    logger.info("Plotting figure '%s'...", name)
    if figure_cfg.get("plotter") in MULTI_ACCESS_PLOTTERS:
        accesses = _load_accesses(cfg)
        builder(figure_cfg, accesses, list(cfg.get("labels") or []) or None).plot()
    else:
        access = _load_access(cfg)
        builder(figure_cfg, access).plot()
    logger.info("Figure '%s' written to %s", name, output_dir())

    show_or_serve(cfg)


if __name__ == "__main__":
    main()
