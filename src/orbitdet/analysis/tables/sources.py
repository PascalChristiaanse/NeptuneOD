"""Row sources: load the artifacts a table needs and return a :class:`Frame`.

A row source owns the artifact loading and the row-level computation that is not
a column: it reads the config, loads the files, and returns the frame the
:class:`~orbitdet.analysis.tables.table.Table` groups.  A grouped table gets the
raw analysis frame and its columns aggregate it; a pre-aggregated table gets one
row per item and its columns select from it.

:data:`ROW_SOURCES` maps the config's ``source`` key to the function.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.frames import analysis_frame
from orbitdet.analysis.statistics import normalized_residuals
from orbitdet.analysis.tables.table import Frame, TableContext
from orbitdet.analysis.weight_calibration import chi2_by_set, write_residuals
from orbitdet.estimation import read_divergence_report
from orbitdet.utility import load_tudat_object

logger = logging.getLogger(__name__)

__all__ = ["ROW_SOURCES"]


def _divergence_reason(report: dict) -> str:
    """Return a one-line description of a divergence sidecar."""
    exception = report.get("exception") or {}
    return f"{exception.get('type', 'unknown error')}: {exception.get('message', '')}".strip()


def _load_estimation_output(cfg: DictConfig):
    """Load the serialized estimation output named by ``cfg.estimation_output``."""
    from tudatpy.estimation import estimation_analysis as est_an

    path = cfg.estimation_output
    report = read_divergence_report(Path(str(path)).parent)
    if report is not None:
        raise FileNotFoundError(
            f"The fit at {path} diverged, so there is no estimation output to "
            f"tabulate: {_divergence_reason(report)}"
        )
    logger.info("Loading estimation output from %s", path)
    return load_tudat_object(est_an.EstimationOutput, path)


def _load_estimation_outputs(cfg: DictConfig) -> dict:
    """Load every fit named by ``cfg.estimation_outputs``, keeping the labels."""
    from tudatpy.estimation import estimation_analysis as est_an

    outputs = {}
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


def _load_observations(cfg: DictConfig):
    """Load the observation collection the fits were run against."""
    from tudatpy.estimation import observations as obs

    path = cfg.observations
    logger.info("Loading observation collection from %s", path)
    return load_tudat_object(obs.ObservationCollection, path)


def _load_standard_frame(cfg: DictConfig) -> pd.DataFrame:
    """Load the standard frame the collection was built from."""
    path = cfg.standard_frame
    logger.info("Loading standard frame from %s", path)
    return pd.read_parquet(path)


def _load_per_fit_collections(cfg: DictConfig) -> dict:
    """Load one filtered collection per fit, keyed by the fit's label."""
    from tudatpy.estimation import observations as obs

    collections = {}
    for label, path in cfg.collections.items():
        logger.info("Loading collection for '%s' from %s", label, path)
        collections[label] = load_tudat_object(obs.ObservationCollection, path)
    return collections


def _load_single_observation_access(cfg: DictConfig) -> ObservationAccess:
    """Load one access layer from ``cfg.observations`` and ``cfg.standard_frame``."""
    from tudatpy.estimation import observations as obs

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


def _load_source_access(cfg: DictConfig) -> dict:
    """Load one access layer per source.

    ``source_observations`` names the sources explicitly, as a label ->
    ``{observations, standard_frame, filtered_observations}`` mapping.  Left
    empty, the combined ``observations`` + ``filtered_observations`` pair is read
    as one source, which is what the estimation stage writes: a single collection
    holding every dataset, which the table groups by ``source_set_id`` anyway.

    A source that names ``filtered_observations`` is marked against it, so the
    accepted set is the fit's actual input rather than the pre-rejection
    collection.
    """
    from tudatpy.estimation import observations as obs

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
        paths_by_source = {
            "all": {
                "observations": str(cfg.observations),
                "standard_frame": str(cfg.standard_frame),
                "filtered_observations": str(cfg.filtered_observations),
            }
        }
    else:
        raise ValueError(
            "A multi-source table needs 'source_observations', or a combined "
            "'observations' + 'filtered_observations' pair."
        )

    sources = {}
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


def _load_collection_datasets(cfg: DictConfig) -> dict:
    """Compose the collection config named by ``cfg.collection_config``."""
    from hydra._internal.config_loader_impl import ConfigLoaderImpl
    from hydra.types import RunMode

    from orbitdet.reproducibility.hydra import _ensure_plugins, _search_path

    path = Path(str(cfg.collection_config)).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Collection config not found: {cfg.collection_config}")

    config_root = path.parent.parent
    config_name = path.relative_to(config_root).with_suffix("").as_posix()

    _ensure_plugins()
    loader = ConfigLoaderImpl(config_search_path=_search_path(config_root))
    logger.info("Composing collection config %s", path)
    composed = loader.load_configuration(config_name, [], run_mode=RunMode.RUN, from_shell=False)

    datasets = composed.get("datasets")
    if not datasets:
        raise ValueError(f"Collection config '{cfg.collection_config}' declares no datasets.")
    logger.info("Collection '%s' holds %d dataset(s).", config_name, len(datasets))
    return datasets


def _load_correction_artifacts(cfg: DictConfig) -> dict:
    """Load the artifacts a correction-impact table reads."""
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


def _accepted_frame(access: ObservationAccess, include_rejected: bool) -> pd.DataFrame:
    """Return the analysis frame, dropping rejected rows unless asked to keep them."""
    frame = analysis_frame(access, unit=None, scan=False, normalized=False)
    if not include_rejected:
        if "rejected" not in frame.columns:
            raise ValueError(
                "The collection carries no 'rejected' column, so the fit's input set "
                "cannot be identified.  Mark the access layer against the "
                "post-rejection collection, or set include_rejected: true."
            )
        frame = frame.loc[~frame["rejected"].astype(bool)]
    return frame


# -- Grouped sources ----------------------------------------------------


def postfit_residuals(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """The post-fit analysis frame, with the exact chi-squared per set."""
    output = _load_estimation_output(cfg)
    observations = _load_observations(cfg)
    standard_frame = _load_standard_frame(cfg)

    chi2_per_set, _ = chi2_by_set(output, observations, standard_frame)
    access = ObservationAccess.build(observations, standard_frame)
    frame = analysis_frame(access, unit=None, scan=False, normalized=True)
    if "rejected" in frame.columns:
        frame = frame.loc[~frame["rejected"].astype(bool)]

    context = TableContext(
        access=access,
        output=output,
        observations=observations,
        standard_frame=standard_frame,
        chi2_per_set=chi2_per_set,
        n_parameters=int(np.asarray(output.final_parameters, dtype=float).size),
    )
    return Frame(data=frame, context=context)


def observation_nights(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """The analysis frame the observation-night counts are computed from."""
    access = _load_single_observation_access(cfg)
    frame = _accepted_frame(access, bool(table_cfg.get("include_rejected", False)))
    return Frame(data=frame, context=TableContext(access=access))


def prefit_residuals(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """The accepted pre-fit frames of every source, concatenated."""
    sources = _load_source_access(cfg)
    frames = []
    for label, access in sources.items():
        if "rejected" not in access.frame.columns:
            raise ValueError(
                f"Source '{label}' has no 'rejected' column, so the accepted set "
                "cannot be identified.  Build the access layer from the "
                "pre-rejection collection and mark it against the post-rejection one."
            )
        frame = access.accepted()
        if frame.empty:
            logger.warning("Source '%s' is empty.", label)
            continue
        frames.append(normalized_residuals(frame))

    if not frames:
        return Frame(data=pd.DataFrame())
    return Frame(data=pd.concat(frames, ignore_index=True))


def outlier_rejection(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """The pre-rejection frame with the rejected rows marked."""
    from tudatpy.estimation import observations as obs

    standard_frame = pd.read_parquet(cfg.standard_frame)
    full = ObservationAccess.build(
        load_tudat_object(obs.ObservationCollection, cfg.observations), standard_frame
    )
    filtered = ObservationAccess.build(
        load_tudat_object(obs.ObservationCollection, cfg.filtered_observations),
        standard_frame,
    )
    full.mark_rejected_against(filtered)
    return Frame(data=full.frame, context=TableContext(access=full))


def weight_assignment(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """The weighted analysis frame, with the exact chi-squared per set."""
    output = _load_estimation_output(cfg)
    observations = _load_observations(cfg)
    standard_frame = _load_standard_frame(cfg)
    select = table_cfg.get("select")

    chi2_per_set, _ = chi2_by_set(output, observations, standard_frame, select=select)
    write_residuals(observations, output)
    access = ObservationAccess.build(observations, standard_frame)
    frame = analysis_frame(access, unit=None, normalized=True)
    frame = frame.loc[~frame["rejected"].astype(bool)]
    if select:
        frame = frame.query(select)

    finite = np.isfinite(frame["sigma_first_rad"]) & np.isfinite(frame["sigma_second_rad"])
    dropped = int((~finite).sum())
    if dropped:
        logger.warning(
            "%d row(s) carry no finite sigma and are not tabulated; the strategy "
            "assigned them no weight.",
            dropped,
        )
    frame = frame.loc[finite]

    context = TableContext(
        access=access,
        output=output,
        observations=observations,
        standard_frame=standard_frame,
        chi2_per_set=chi2_per_set,
        n_parameters=int(np.asarray(output.final_parameters, dtype=float).size),
        select=select,
    )
    return Frame(data=frame, context=context)


# -- Pre-aggregated sources ---------------------------------------------


def parameters(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """One row per estimated parameter."""
    from orbitdet.analysis.tables.parameter_table import build_parameter_frame

    output = _load_estimation_output(cfg)
    frame = build_parameter_frame(
        output,
        table_cfg.get("parameter_names"),
        angle_parameters=table_cfg.get("angle_parameters"),
        angle_unit=table_cfg.get("angle_unit", "rad"),
    )
    return Frame(data=frame)


def goodness_of_fit(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """One row per fit, with its residual RMS and per-RSW-component maxima."""
    from orbitdet.analysis.tables.goodness_of_fit import build_goodness_of_fit_frame

    outputs = _load_estimation_outputs(cfg)
    observations = _load_observations(cfg)
    frame = build_goodness_of_fit_frame(outputs, observations, labels=table_cfg.get("labels"))
    return Frame(data=frame)


def sweep(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """One row per specification of a parameter-combination sweep."""
    from orbitdet.analysis.tables.sweep_comparison import (
        build_sweep_frame,
        summarise_fit,
    )

    sweep_dir = Path(str(cfg.sweep_dir))
    specifications = _read_specifications(Path(str(cfg.sweep_csv)))
    convergence_cfg = cfg.get("convergence") or {}
    plateau_window = convergence_cfg.get("plateau_window")
    plateau_tolerance = convergence_cfg.get("plateau_tolerance")

    rows = []
    for specification in specifications:
        loaded = _load_fit(sweep_dir, specification["directory"])
        if loaded is None:
            continue
        output, log_text = loaded
        options = {}
        if plateau_window is not None:
            options["plateau_window"] = int(plateau_window)
        if plateau_tolerance is not None:
            options["plateau_tolerance"] = float(plateau_tolerance)
        row = summarise_fit(specification, output, log_text, **options)
        logger.info(
            "%s: converged=%s rms=%.4e",
            specification["slug"],
            row["converged"],
            row["rms"],
        )
        rows.append(row)

    frame = build_sweep_frame(specifications, rows)
    # The comparison table shows the truth table, the verdict and the residual
    # RMS.  The per-component diagnostics the frame also carries are for a
    # goodness-of-fit table, not this one, so they are dropped here rather than
    # listed in a config that would then have to name every group's toggles.
    return Frame(data=frame.drop(columns=[c for c in _SWEEP_DIAGNOSTICS if c in frame.columns]))


def bibliography(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """One row per paper the collection's datasets cite."""
    from orbitdet.analysis.tables.bibliography import build_bibliography_frame

    datasets = _load_collection_datasets(cfg)
    return Frame(data=build_bibliography_frame(datasets))


def transit_components(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """One row per (source, component) of the transit error decomposition."""
    from orbitdet.analysis.tables.gaia_transit_error_components import (
        build_transit_components_frame,
    )

    access = _load_single_observation_access(cfg)
    frame = build_transit_components_frame(
        access,
        basis=table_cfg.get("basis", "scan"),
        transit_gap_seconds=table_cfg.get("transit_gap_seconds", 1800.0),
        include_rejected=bool(table_cfg.get("include_rejected", False)),
        to_unit=table_cfg.get("to_unit", "mas"),
        by=table_cfg.get("by"),
        source_labels=table_cfg.get("source_labels"),
    )
    return Frame(data=frame)


def systematics(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """One row per (diagnostic, component) of the Gaia residual systematics."""
    from orbitdet.analysis.tables.gaia_residual_systematics import (
        build_systematics_frame,
    )

    access = _load_single_observation_access(cfg)
    frame = build_systematics_frame(
        access,
        transit_gap_seconds=table_cfg.get("transit_gap_seconds", 1800.0),
        include_rejected=bool(table_cfg.get("include_rejected", False)),
        n_lag_bins=int(table_cfg.get("n_lag_bins", 12)),
        ljung_box_lags=int(table_cfg.get("ljung_box_lags", 10)),
        alpha=float(table_cfg.get("alpha", 0.05)),
        magnitude_column=str(table_cfg.get("magnitude_column", "g_mag")),
    )
    return Frame(data=frame)


def correction_impact(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """One row per (correction, provenance group)."""
    from orbitdet.analysis.tables.correction_impact import (
        build_correction_impact_frame,
    )

    artifacts = _load_correction_artifacts(cfg)
    frame = build_correction_impact_frame(
        artifacts["standard_frame"],
        ledger=artifacts["ledger"],
        access=artifacts["access"],
        to_unit=table_cfg.get("to_unit", "mas"),
    )
    return Frame(data=frame)


def weight_overview(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """One row per weighting strategy, pooled over the scored rows."""
    from orbitdet.analysis.tables.weight_assignment import build_weight_overview_frame

    outputs = _load_estimation_outputs(cfg)
    collections = _load_per_fit_collections(cfg)
    standard_frame = _load_standard_frame(cfg)
    frame = build_weight_overview_frame(
        outputs,
        collections,
        standard_frame,
        select=table_cfg.get("select"),
        to_unit=table_cfg.get("to_unit", "arcsec"),
        labels=table_cfg.get("labels"),
        lags=int(table_cfg.get("lags", 20)),
    )
    return Frame(data=frame)


def weighting_sensitivity(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """One row per weighting strategy, with its goodness-of-fit metrics."""
    from orbitdet.analysis.tables.weighting_sensitivity import (
        build_weighting_sensitivity_frame,
    )

    outputs = _load_estimation_outputs(cfg)
    collections = _load_per_fit_collections(cfg)
    standard_frame = _load_standard_frame(cfg)
    frame = build_weighting_sensitivity_frame(
        outputs,
        collections,
        standard_frame,
        select=table_cfg.get("select"),
        labels=table_cfg.get("labels"),
        lags=int(table_cfg.get("lags", 20)),
    )
    return Frame(data=frame)


#: Columns :func:`build_sweep_frame` derives that the comparison table does not
#: show.  They describe the residual vector rather than the fit, and belong to a
#: goodness-of-fit table.
_SWEEP_DIAGNOSTICS: tuple[str, ...] = (
    "label",
    "best_iteration",
    "n_residuals",
    "max_abs",
    "rms_R",
    "rms_S",
    "rms_W",
)


def _read_specifications(sweep_csv: Path) -> list[dict]:
    """Return the sweep's specifications, one per CSV row.

    ``slug`` is the row's position, which is what the table shows; ``directory``
    is the fit's folder, built the way the rule's ``Paramspace`` builds it.
    """
    from orbitdet.sweep_slugs import specification_slug

    frame = pd.read_csv(sweep_csv)
    return [
        {
            "slug": f"{index:02d}",
            "directory": specification_slug(row),
            **{column: bool(value) for column, value in row.items()},
        }
        for index, row in enumerate(frame.to_dict("records"))
    ]


def _load_fit(sweep_dir: Path, slug: str):
    """Load one specification's estimation output and solver log, or ``None``."""
    from tudatpy.estimation import estimation_analysis as est_an

    output_path = sweep_dir / slug / "estimation_output.tudat"
    report = read_divergence_report(sweep_dir / slug)
    if report is not None:
        exception = report.get("exception") or {}
        logger.warning(
            "Fit '%s' diverged (%s: %s); reporting it as not converged.",
            slug,
            exception.get("type", "unknown error"),
            exception.get("message", ""),
        )
        return None

    if not output_path.exists():
        logger.warning("No estimation output for '%s' at %s", slug, output_path)
        return None

    logger.info("Loading estimation output for '%s' from %s", slug, output_path)
    output = load_tudat_object(est_an.EstimationOutput, str(output_path))

    log_path = sweep_dir / slug / "estimation_log.log"
    if log_path.exists():
        log_text = log_path.read_text(errors="replace")
    else:
        logger.warning(
            "No solver log for '%s' at %s; reporting it as not converged", slug, log_path
        )
        log_text = ""
    return output, log_text


#: Config ``source`` name to row source function.
ROW_SOURCES = {
    "postfit_residuals": postfit_residuals,
    "observation_nights": observation_nights,
    "prefit_residuals": prefit_residuals,
    "outlier_rejection": outlier_rejection,
    "weight_assignment": weight_assignment,
    "parameters": parameters,
    "goodness_of_fit": goodness_of_fit,
    "sweep": sweep,
    "bibliography": bibliography,
    "transit_components": transit_components,
    "systematics": systematics,
    "correction_impact": correction_impact,
    "weight_overview": weight_overview,
    "weighting_sensitivity": weighting_sensitivity,
}
