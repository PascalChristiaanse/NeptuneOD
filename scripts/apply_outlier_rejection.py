"""Pipeline stage: apply outlier rejection to a pre-fit residual collection.

The estimation stage used to be the only place the configured outlier rejection
was applied: it computed the pre-fit residuals, ran the
:class:`~orbitdet.observations.outlier_rejection.OutlierEngine`, and saved the
filtered collection and the rejection report.  That made the outlier-rejection
figures and the pre-fit tables depend on a full estimation run, even though the
rejection itself needs neither the estimator nor the environment.

This stage separates the rejection from the estimation.  It loads a collection
that already carries its pre-fit residuals, builds the
:class:`~orbitdet.analysis.ObservationAccess` layer from the standard frame, and
applies the configured strategies directly.  The current strategies
(``residual_threshold`` and ``epoch_filter``) read only the stored residuals and
the standard-frame columns, so no SPICE kernels, no environment and no
propagation are needed.

Artifacts written into the Hydra run directory:

``filtered_observations.tudat``
    The post-rejection collection.  Diffing it against the input collection
    marks the rejected rows, which is what the outlier-rejection figures and the
    pre-fit tables read.
``outlier_rejection_metadata.json``
    The per-set rejection report: how many observations each set held, how many
    survived and which epochs were removed, with the per-strategy breakdown.

Runnable standalone::

    python scripts/apply_outlier_rejection.py \\
        observations=results/prefit_residuals/voyager/prefit/observations.tudat \\
        standard_frame=results/prefit_residuals/voyager/prefit/standard_frame.parquet

or as a Snakemake rule, which pins the input and output paths.
"""

import json
import logging
import os

import hydra
import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tudatpy.estimation import observations as obs

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.set_view import SetView
from orbitdet.observations.outlier_rejection import OutlierEngine, get_set_identifier
from orbitdet.reproducibility import enforce_initialization, initialize
from orbitdet.utility import load_tudat_object, save_tudat_object

logger = logging.getLogger(__name__)


def _rejection_enabled(outlier_cfg: DictConfig | None) -> bool:
    """Return whether the outlier-rejection config enables rejection."""
    return outlier_cfg is not None and bool(outlier_cfg.get("enabled", False))


def _max_abs_residual(collection) -> float:
    """Return the largest absolute residual in the collection, or 0.0."""
    largest = 0.0
    for observation_set in collection.get_single_observation_sets():
        residuals = np.asarray(observation_set.residuals, dtype=float)
        if residuals.size:
            largest = max(largest, float(np.max(np.abs(residuals))))
    return largest


def _no_rejection_metadata(collection, access) -> dict:
    """Build the report for a disabled rejection config.

    Mirrors the engine's summary shape so a consumer can read the report
    whether or not rejection ran.
    """
    per_set = []
    for set_index, observation_set in enumerate(collection.get_single_observation_sets()):
        view = SetView.build(access, set_index)
        source_set_id = ""
        try:
            values = view.column("source_set_id")
            if len(values):
                source_set_id = values[0]
        except KeyError:
            pass
        obs_code = get_set_identifier(observation_set)
        set_id = f"{source_set_id}_{obs_code}" if source_set_id else obs_code
        n_total = len(observation_set.observation_times)
        per_set.append(
            {
                "set_id": set_id,
                "strategies": [],
                "n_accepted": n_total,
                "n_rejected": 0,
                "n_total": n_total,
            }
        )

    total = sum(entry["n_total"] for entry in per_set)
    return {
        "n_sets": len(per_set),
        "n_total_observations": total,
        "n_accepted": total,
        "n_rejected": 0,
        "per_set": per_set,
    }


def apply_rejection(collection, standard_frame, outlier_cfg):
    """Apply the configured outlier rejection to *collection*.

    Parameters
    ----------
    collection : obs.ObservationCollection
        The collection carrying the pre-fit residuals.
    standard_frame : pd.DataFrame
        The standard frame the collection was built from.
    outlier_cfg : DictConfig | None
        The ``outlier_rejection`` config node.

    Returns
    -------
    tuple[obs.ObservationCollection, dict]
        The post-rejection collection and the rejection report.
    """
    access = ObservationAccess.build(collection, standard_frame)
    if not _rejection_enabled(outlier_cfg):
        logger.info("Outlier rejection is disabled; returning the collection unchanged.")
        return collection, _no_rejection_metadata(collection, access)

    engine = OutlierEngine.from_config(outlier_cfg)
    # The configured strategies read the stored residuals and the standard-frame
    # columns; none of them needs the system of bodies.  Passing ``None`` is what
    # keeps this stage free of SPICE and the environment.
    filtered, metadata = engine.apply(collection, None, access=access)
    logger.info(
        "Outlier rejection complete: %d accepted, %d rejected out of %d",
        metadata["n_accepted"],
        metadata["n_rejected"],
        metadata["n_total_observations"],
    )
    return filtered, metadata


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="apply_outlier_rejection",
)
@enforce_initialization
def main(cfg: DictConfig):
    output_dir = HydraConfig.get().runtime.output_dir

    initialize(cfg)

    logger.info("Loading observation collection from %s", cfg.observations)
    collection = load_tudat_object(obs.ObservationCollection, cfg.observations)
    n_observations = sum(
        observation_set.number_of_observables
        for observation_set in collection.get_single_observation_sets()
    )
    logger.info(
        "Observation collection loaded with %d observation(s) in %d set(s).",
        n_observations,
        len(collection.get_single_observation_sets()),
    )

    if _max_abs_residual(collection) == 0.0:
        logger.warning(
            "Every residual in the collection is zero.  The outlier-rejection "
            "strategies threshold the stored residuals, so this stage expects the "
            "output of the pre-fit residual stage, not the collection stage."
        )

    logger.info("Loading standard frame from %s", cfg.standard_frame)
    standard_frame = pd.read_parquet(cfg.standard_frame)

    outlier_cfg = OmegaConf.select(cfg, "outlier_rejection")
    filtered, metadata = apply_rejection(collection, standard_frame, outlier_cfg)

    filtered_path = save_tudat_object(filtered, os.path.join(output_dir, "filtered_observations"))
    logger.info("Filtered observation collection saved to %s", filtered_path)

    metadata_path = os.path.join(output_dir, "outlier_rejection_metadata.json")
    with open(metadata_path, "w") as handle:
        json.dump(metadata, handle, indent=2, default=str)
    logger.info("Outlier rejection metadata saved to %s", metadata_path)

    logger.info("apply_outlier_rejection stage completed.")


if __name__ == "__main__":
    main()
