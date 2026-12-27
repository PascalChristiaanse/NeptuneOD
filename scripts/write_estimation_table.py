"""Pipeline stage: write one table from a saved estimation output.

This is the table counterpart of ``scripts/plot_estimation_figure.py``.  It
loads a serialized :class:`~tudatpy.estimation.estimation_analysis.EstimationOutput`,
builds the full per-parameter dataframe from it, and publishes the column
selection the table config asks for.  No estimation is re-run.

Runnable standalone::

    python scripts/write_estimation_table.py \\
        table_config=conf/tables/parameter_change.yaml \\
        estimation_output=results/initial_state_estimation/IAU2015/jacobson2009/estimation_output.tudat

or as a Snakemake rule, which passes the same overrides.

The table is written to ``<hydra.run.dir>/<output_file stem>`` as CSV and
Markdown, plus one LaTeX file per style the table config's ``writer`` block
names (``booktabs`` and ``aa`` by default in the shipped configs).

Why one wide frame
------------------
The artifact carries the parameter history, the final parameters, the formal
errors and the covariance.  Rather than have every table re-read the artifact
and recompute the same derived quantities, the script builds **one** dataframe
with everything derivable from it, and the table config selects the columns it
shows.  A new table is therefore a config file, not a class.

Table selection
---------------
Each table config names its producer class with a ``table`` key (e.g.
``table: "EstimationParameterTable"``).  The registry maps that class name to
the class, so one config file per table instance can share a single producer.

Single-fit and multi-fit tables
-------------------------------
Most tables describe one fit and read ``estimation_output``.  A comparison
table describes several, so it reads ``estimation_outputs`` - a mapping of
label to path - and ``observations``, the collection the fits were run against.
Which of the two a producer needs is declared in :data:`MULTI_FIT_TABLES`, so
the script stays free of per-table knowledge.
"""

import logging
from pathlib import Path

import hydra
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from tudatpy.estimation import estimation_analysis as est_an

from orbitdet.analysis.tables import (
    PARAMETER_COLUMNS,
    BibliographyTable,
    CorrectionImpactTable,
    EstimationParameterTable,
    GaiaResidualSystematicsTable,
    GaiaTransitErrorComponentsTable,
    GoodnessOfFitTable,
    ObservationNightCountTable,
    OutlierRejectionTable,
    PostfitResidualSummaryTable,
    PrefitResidualSummaryTable,
    TableView,
    WeightAssignmentTable,
    WeightingSensitivityTable,
    WeightOverviewTable,
    attach_table_config,
    build_writers,
    resolve_table_builder,
)
from orbitdet.estimation import read_divergence_report
from orbitdet.reproducibility import enforce_initialization, initialize
from orbitdet.utility import load_tudat_object

logger = logging.getLogger(__name__)


#: Every table producer this script can write, keyed by the class name a table
#: config declares with its ``table`` key.  Each class takes
#: ``(estimation_output, **options)`` and its ``._build()`` returns the wide
#: dataframe the config selects from.
TABLE_BUILDERS = {
    "BibliographyTable": BibliographyTable,
    "CorrectionImpactTable": CorrectionImpactTable,
    "EstimationParameterTable": EstimationParameterTable,
    "GoodnessOfFitTable": GoodnessOfFitTable,
    "GaiaResidualSystematicsTable": GaiaResidualSystematicsTable,
    "GaiaTransitErrorComponentsTable": GaiaTransitErrorComponentsTable,
    "ObservationNightCountTable": ObservationNightCountTable,
    "OutlierRejectionTable": OutlierRejectionTable,
    "PostfitResidualSummaryTable": PostfitResidualSummaryTable,
    "PrefitResidualSummaryTable": PrefitResidualSummaryTable,
    "WeightAssignmentTable": WeightAssignmentTable,
    "WeightingSensitivityTable": WeightingSensitivityTable,
    "WeightOverviewTable": WeightOverviewTable,
}

#: Producers that compare several fits.  They take a label -> output mapping
#: plus the observation collection, instead of a single estimation output.
MULTI_FIT_TABLES = {"GoodnessOfFitTable", "WeightingSensitivityTable"}

#: Multi-fit producers that also need the standard frame, because they query its
#: provenance columns to scope the rows they score.
MULTI_FIT_FRAME_TABLES = {"WeightingSensitivityTable"}

#: Multi-fit producers that need one observation collection *per fit*, because
#: each fit rejects a different set of rows and its residuals only align with its
#: own filtered collection.  They read ``cfg.collections``, a label -> path map.
PER_FIT_COLLECTION_TABLES = {"WeightingSensitivityTable"}

#: Producers that read observation collections rather than an estimation output.
#: They take the pre-rejection and post-rejection access layers, because the
#: rejected rows only exist in the first and the rejection flag only in the
#: second.
OBSERVATION_TABLES = {"OutlierRejectionTable"}

#: Producers that summarise several observation collections, one per source.
#: They take a label -> access-layer mapping, read from ``cfg.source_observations``.
MULTI_SOURCE_TABLES = {"PrefitResidualSummaryTable"}

#: Producers that read one observation collection and need no rejection diff.
#: They take a single access layer, built from ``cfg.observations``.
SINGLE_OBSERVATION_TABLES = {
    "GaiaResidualSystematicsTable",
    "GaiaTransitErrorComponentsTable",
    "ObservationNightCountTable",
}

#: Producers that tabulate the weights a strategy assigned and score the fit's
#: residuals against them.  They take the estimation output, the *filtered*
#: collection whose sets carry the applied weights, and the standard frame.
WEIGHT_ASSIGNMENT_TABLES = {"WeightAssignmentTable"}

#: Producers that tabulate the weights several strategies assigned.  They take a
#: label -> estimation-output mapping and a label -> collection mapping, both
#: read from ``cfg.estimation_outputs`` and ``cfg.collections``, plus the shared
#: standard frame.
WEIGHT_OVERVIEW_TABLES = {"WeightOverviewTable"}

#: Producers that score one fit's residuals against the collection it was run
#: against.  They take the estimation output, the *filtered* collection (whose
#: sets carry the applied weights and whose observation order the residuals are
#: laid out in) and the standard frame.
POSTFIT_TABLES = {"PostfitResidualSummaryTable"}

#: Producers that describe the ingestion path rather than a fit.  They take the
#: standard frame, the correction ledger and - when the residual statistics are
#: wanted - the access layer, all read from ``cfg``.
CORRECTION_TABLES = {"CorrectionImpactTable"}

#: Producers that read a collection config rather than an artifact.  They take
#: the composed config's ``datasets`` mapping, read from ``cfg.collection_config``.
COLLECTION_TABLES = {"BibliographyTable"}

#: Keys of a table config that describe the table rather than the producer.
_TABLE_KEYS = ("table", "output_file", "writer", "columns")


def _load_estimation_output(cfg: DictConfig) -> est_an.EstimationOutput:
    """Load the serialized estimation output named by ``cfg.estimation_output``.

    Raises
    ------
    FileNotFoundError
        If the fit diverged.  A diverged fit has no parameters to tabulate, and
        a table of NaNs would be worse than no table, so the stage fails with
        the reason rather than publishing one.
    """
    path = cfg.estimation_output
    report = read_divergence_report(Path(str(path)).parent)
    if report is not None:
        raise FileNotFoundError(
            f"The fit at {path} diverged, so there is no estimation output to "
            f"tabulate: {_divergence_reason(report)}"
        )
    logger.info("Loading estimation output from %s", path)
    return load_tudat_object(est_an.EstimationOutput, path)


def _load_estimation_outputs(cfg: DictConfig) -> dict[str, est_an.EstimationOutput]:
    """Load every fit named by ``cfg.estimation_outputs``, keeping the labels.

    A diverged fit is skipped with a warning: a comparison table is still
    meaningful without it, and the sweep comparison table is where a diverged
    fit is reported as such.
    """
    outputs: dict[str, est_an.EstimationOutput] = {}
    for label, path in cfg.estimation_outputs.items():
        report = read_divergence_report(Path(str(path)).parent)
        if report is not None:
            logger.warning(
                "Skipping diverged fit '%s' at %s: %s",
                label,
                path,
                _divergence_reason(report),
            )
            continue
        logger.info("Loading estimation output '%s' from %s", label, path)
        outputs[str(label)] = load_tudat_object(est_an.EstimationOutput, str(path))
    if not outputs:
        raise ValueError("Every fit named by cfg.estimation_outputs diverged; nothing to compare.")
    return outputs


def _divergence_reason(report: dict) -> str:
    """Return a one-line description of a divergence sidecar."""
    exception = report.get("exception") or {}
    return f"{exception.get('type', 'unknown error')}: {exception.get('message', '')}".strip()


def _load_observations(cfg: DictConfig):
    """Load the observation collection the fits were run against."""
    from tudatpy.estimation import observations as obs

    path = cfg.observations
    logger.info("Loading observation collection from %s", path)
    return load_tudat_object(obs.ObservationCollection, path)


def _load_standard_frame(cfg: DictConfig):
    """Load the standard frame the collection was built from."""
    import pandas as pd

    path = cfg.standard_frame
    logger.info("Loading standard frame from %s", path)
    return pd.read_parquet(path)


def _load_per_fit_collections(cfg: DictConfig) -> dict:
    """Load one filtered collection per fit, keyed by the fit's label.

    Each fit rejects a different set of rows, so its residuals only align with its
    own filtered collection.  ``cfg.collections`` maps label to path.
    """
    from tudatpy.estimation import observations as obs

    collections = {}
    for label, path in cfg.collections.items():
        logger.info("Loading collection for '%s' from %s", label, path)
        collections[label] = load_tudat_object(obs.ObservationCollection, path)
    return collections


def _load_observation_access(cfg: DictConfig) -> tuple:
    """Load the pre-rejection and post-rejection access layers.

    The rejected rows only carry a residual in the collection saved *before*
    rejection, and the rejection flag only exists once the filtered collection is
    diffed against it, so both are needed.
    """
    import pandas as pd
    from tudatpy.estimation import observations as obs

    from orbitdet.analysis import ObservationAccess

    standard_frame = pd.read_parquet(cfg.standard_frame)

    logger.info("Loading pre-rejection collection from %s", cfg.observations)
    full = ObservationAccess.build(
        load_tudat_object(obs.ObservationCollection, cfg.observations), standard_frame
    )

    logger.info("Loading filtered collection from %s", cfg.filtered_observations)
    filtered = ObservationAccess.build(
        load_tudat_object(obs.ObservationCollection, cfg.filtered_observations),
        standard_frame,
    )
    return full, filtered


def _load_single_observation_access(cfg: DictConfig):
    """Load one access layer from ``cfg.observations`` and ``cfg.standard_frame``.

    Used by the tables that describe a single collection and need no rejection
    diff.  When ``cfg.filtered_observations`` is also given the layer is marked
    against it, so ``include_rejected: false`` can drop the rows the fit
    discarded; without it the collection carries no ``rejected`` flag and every
    row contributes.
    """
    import pandas as pd
    from tudatpy.estimation import observations as obs

    from orbitdet.analysis import ObservationAccess

    standard_frame = pd.read_parquet(cfg.standard_frame)
    logger.info("Loading collection from %s", cfg.observations)
    access = ObservationAccess.build(
        load_tudat_object(obs.ObservationCollection, cfg.observations), standard_frame
    )

    filtered_path = cfg.get("filtered_observations")
    if filtered_path:
        logger.info("Marking against %s", filtered_path)
        filtered = ObservationAccess.build(
            load_tudat_object(obs.ObservationCollection, filtered_path), standard_frame
        )
        access.mark_rejected_against(filtered)
        logger.info("%d rejected of %d.", int(access.frame["rejected"].sum()), len(access.frame))
    return access


def _load_correction_artifacts(cfg: DictConfig) -> dict:
    """Load the artifacts a correction-impact table reads.

    The standard frame is the authority on the reorientation correction, the
    ledger on the in-place ones, and the access layer on the residuals.  The
    ledger and the access layer are optional: without them the table still
    reports the corrections it can derive, and marks the rest as not applied
    rather than as zero.
    """
    import pandas as pd

    from orbitdet.analysis import ObservationAccess

    standard_frame = pd.read_parquet(cfg.standard_frame)
    logger.info("Loading standard frame from %s", cfg.standard_frame)

    ledger_path = cfg.get("correction_ledger")
    ledger = None
    if ledger_path:
        logger.info("Loading correction ledger from %s", ledger_path)
        ledger = pd.read_parquet(ledger_path)

    access = None
    if cfg.get("observations"):
        from tudatpy.estimation import observations as obs

        logger.info("Loading collection from %s", cfg.observations)
        access = ObservationAccess.build(
            load_tudat_object(obs.ObservationCollection, cfg.observations), standard_frame
        )

    return {"standard_frame": standard_frame, "ledger": ledger, "access": access}


def _load_collection_datasets(cfg: DictConfig) -> dict:
    """Compose the collection config named by ``cfg.collection_config`` and return its datasets.

    A bibliography table describes the collection rather than a fit, so it reads
    the collection config itself: the datasets it names are the papers the
    chapter cites.  The config is composed with Hydra's own loader, so its
    ``defaults`` list resolves exactly as it does when the collection is built -
    a hand-rolled YAML merge would miss the nested collection fragments.

    Args:
        cfg: The run configuration, carrying the collection config's path in
            ``cfg.collection_config``.

    Returns:
        The composed config's ``datasets`` mapping, keyed by dataset name.

    Raises:
        ValueError: If the config names no collection, or the collection declares
            no datasets.
    """
    from hydra._internal.config_loader_impl import ConfigLoaderImpl
    from hydra.types import RunMode

    from orbitdet.reproducibility.hydra import _ensure_plugins, _search_path

    path = Path(str(cfg.collection_config)).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Collection config not found: {cfg.collection_config}")

    # The config root is the ``conf`` directory the collection lives under, so
    # its ``/collection/...`` and ``/datasets/...`` defaults resolve.
    config_root = path.parent.parent
    config_name = path.relative_to(config_root).with_suffix("").as_posix()

    _ensure_plugins()
    loader = ConfigLoaderImpl(config_search_path=_search_path(config_root))
    logger.info("Composing collection config %s", path)
    composed = loader.load_configuration(
        config_name, [], run_mode=RunMode.RUN, from_shell=False
    )

    datasets = composed.get("datasets")
    if not datasets:
        raise ValueError(f"Collection config '{cfg.collection_config}' declares no datasets.")
    logger.info("Collection '%s' holds %d dataset(s).", config_name, len(datasets))
    return datasets


def _producer_options(table_cfg: DictConfig) -> dict:
    """Return the producer keyword arguments declared by the table config.

    Everything that describes the table itself is removed; the rest is passed
    through, which keeps the script free of per-table knowledge.
    """
    options = dict(table_cfg)
    for key in _TABLE_KEYS:
        options.pop(key, None)
    return options


def _output_stem(cfg: DictConfig, table_cfg: DictConfig, table_name: str) -> str:
    """Return the stem the table's files are written under.

    ``output_name`` on the run config wins, so a rule that writes the same table
    once per model can keep the files apart.  Otherwise the table config's
    ``output_file`` names the output, and the config's own stem is the fallback.
    """
    override = cfg.get("output_name")
    if override:
        return Path(str(override)).stem
    return Path(str(table_cfg.get("output_file", table_name))).stem


def _load_source_access(cfg: DictConfig) -> dict:
    """Load one access layer per source.

    Two ways to name the sources, in precedence order:

    ``source_observations``
        An explicit ``label -> {observations, standard_frame}`` mapping.
    ``sources`` + ``source_folder``
        A list of source names and the folder holding them, each laid out as
        ``<folder>/<source>/prefit/{observations.tudat,standard_frame.parquet}``.
        This is the shape the pre-fit chapter writes, and it is what a rule
        passes: Hydra's override grammar cannot carry a nested mapping on the
        command line.

    A source may also name ``filtered_observations``.  When it does, the access
    layer is marked against that collection, so ``accepted()`` returns the fit's
    actual input set.  Without it the collection carries no ``rejected`` flag and
    the table would report pre-rejection statistics - which is a large error on a
    source with a few bad points, so the producer refuses it.
    """
    import pandas as pd
    from tudatpy.estimation import observations as obs

    from orbitdet.analysis import ObservationAccess

    explicit = cfg.get("source_observations") or {}
    if explicit:
        paths_by_source = {
            str(label): {
                "observations": str(paths["observations"]),
                "standard_frame": str(paths["standard_frame"]),
                "filtered_observations": (
                    str(paths["filtered_observations"])
                    if paths.get("filtered_observations")
                    else None
                ),
            }
            for label, paths in explicit.items()
        }
    elif cfg.get("observations") and cfg.get("filtered_observations"):
        # One combined collection holding every source.  The estimation stage
        # writes exactly this pair, and the producer groups by ``source_set_id``
        # anyway, so a single entry is enough.
        paths_by_source = {
            "all": {
                "observations": str(cfg.observations),
                "standard_frame": str(cfg.standard_frame),
                "filtered_observations": str(cfg.filtered_observations),
            }
        }
    else:
        folder = cfg.get("source_folder")
        sources = cfg.get("sources")
        if not folder or not sources:
            raise ValueError(
                "A multi-source table needs 'source_observations', a combined "
                "'observations' + 'filtered_observations' pair, or both 'sources' "
                "and 'source_folder'."
            )
        paths_by_source = {
            str(source): {
                "observations": f"{folder}/{source}/prefit/observations.tudat",
                "standard_frame": f"{folder}/{source}/prefit/standard_frame.parquet",
                "filtered_observations": None,
            }
            for source in sources
        }

    sources: dict = {}
    for label, paths in paths_by_source.items():
        logger.info("Loading source '%s' from %s", label, paths["observations"])
        collection = load_tudat_object(obs.ObservationCollection, paths["observations"])
        standard_frame = pd.read_parquet(paths["standard_frame"])
        access = ObservationAccess.build(collection, standard_frame)

        filtered_path = paths.get("filtered_observations")
        if filtered_path:
            logger.info("Marking source '%s' against %s", label, filtered_path)
            filtered = ObservationAccess.build(
                load_tudat_object(obs.ObservationCollection, filtered_path),
                standard_frame,
            )
            access.mark_rejected_against(filtered)
            logger.info(
                "Source '%s': %d rejected of %d.",
                label,
                int(access.frame["rejected"].sum()),
                len(access.frame),
            )

        sources[label] = access
    return sources


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="write_estimation_table",
)
@enforce_initialization
def main(cfg: DictConfig):
    # The table's name is the stem of its config file, so a rule only has to
    # name the file.  There is no global ``table`` key to keep in sync.
    table_name = Path(cfg.table_config).stem

    cfg = attach_table_config(cfg, table_name)
    table_cfg = cfg.tables[table_name]
    builder = resolve_table_builder(TABLE_BUILDERS, table_cfg)

    # ``initialize`` writes the run metadata and freezes the config, so it runs
    # after the table config has been merged in.
    initialize(cfg)

    options = _producer_options(table_cfg)
    if table_cfg.get("table") in MULTI_SOURCE_TABLES:
        logger.info("Building the multi-source residual summary frame...")
        frame = builder(_load_source_access(cfg), **options)._build()
    elif table_cfg.get("table") in POSTFIT_TABLES:
        logger.info("Building the post-fit residual summary frame...")
        frame = builder(
            _load_estimation_output(cfg),
            observations=_load_observations(cfg),
            standard_frame=_load_standard_frame(cfg),
            **options,
        )._build()
    elif table_cfg.get("table") in OBSERVATION_TABLES:
        logger.info("Building the outlier-rejection summary frame...")
        full, filtered = _load_observation_access(cfg)
        frame = builder(full, filtered, **options)._build()
    elif table_cfg.get("table") in SINGLE_OBSERVATION_TABLES:
        logger.info("Building the single-collection frame for '%s'...", table_cfg.get("table"))
        frame = builder(_load_single_observation_access(cfg), **options)._build()
    elif table_cfg.get("table") in WEIGHT_ASSIGNMENT_TABLES:
        logger.info("Building the weight-assignment frame...")
        frame = builder(
            _load_estimation_output(cfg),
            observations=_load_observations(cfg),
            standard_frame=_load_standard_frame(cfg),
            **options,
        )._build()
    elif table_cfg.get("table") in WEIGHT_OVERVIEW_TABLES:
        logger.info("Building the weight-overview frame...")
        frame = builder(
            _load_estimation_outputs(cfg),
            _load_per_fit_collections(cfg),
            _load_standard_frame(cfg),
            **options,
        )._build()
    elif table_cfg.get("table") in CORRECTION_TABLES:
        logger.info("Building the correction-impact frame...")
        frame = builder(**_load_correction_artifacts(cfg), **options)._build()
    elif table_cfg.get("table") in COLLECTION_TABLES:
        logger.info("Building the collection bibliography frame...")
        frame = builder(_load_collection_datasets(cfg), **options)._build()
    elif table_cfg.get("table") in MULTI_FIT_TABLES:
        logger.info("Building the comparison frame...")
        extra = {}
        if table_cfg.get("table") in MULTI_FIT_FRAME_TABLES:
            extra["standard_frame"] = _load_standard_frame(cfg)
        if table_cfg.get("table") in PER_FIT_COLLECTION_TABLES:
            extra["collections"] = _load_per_fit_collections(cfg)
        else:
            extra["observations"] = _load_observations(cfg)
        frame = builder(
            _load_estimation_outputs(cfg),
            **extra,
            **options,
        )._build()
    else:
        report = read_divergence_report(Path(str(cfg.estimation_output)).parent)
        if report is not None:
            # A diverged fit has no parameters to tabulate.  The rule still
            # declares the table files, so an empty table is published: the
            # LaTeX writers render it as a comment, which compiles, and the
            # reason is in the log and in the divergence sidecar.
            logger.warning(
                "The fit at %s diverged (%s); publishing an empty table.",
                cfg.estimation_output,
                _divergence_reason(report),
            )
            frame = pd.DataFrame(columns=list(PARAMETER_COLUMNS))
        else:
            logger.info("Building the estimation parameter frame...")
            frame = builder(_load_estimation_output(cfg), **options)._build()

    logger.info("Writing table '%s'...", table_name)
    TableView(
        frame,
        name=_output_stem(cfg, table_cfg, table_name),
        columns=table_cfg.get("columns"),
        writers=build_writers(table_cfg.get("writer")),
    ).publish()
    logger.info("Table '%s' written to %s", table_name, HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()
