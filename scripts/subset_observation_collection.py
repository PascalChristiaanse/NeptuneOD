"""Pipeline stage: take a slice of an observation collection.

This stage turns one collection into the per-source collections the residual
figures need.  The residual plotters draw every row of the collection they are
given, so a figure that must show one source only needs a collection holding
that source only.

Why the slice comes from the fit's collection
---------------------------------------------
Rebuilding the slice from the dataset configs would produce a *different*
collection: one that never saw the estimation's outlier rejection, so the
post-fit figures would draw the observations the fit discarded.  Slicing the
collection the fit actually used keeps the figures and the fit describing the
same observations.

The stage computes no residuals and draws no figures, and it needs no
environment: subsetting is pure data manipulation over the collection and the
frame that describes it.

Runnable standalone::

    python scripts/subset_observation_collection.py \\
        observations=results/final_ephemeris/estimation/filtered_observations.tudat \\
        standard_frame=results/final_ephemeris/observation_collection/standard_frame.parquet \\
        select="data_source == 'nsdb'"

or as a Snakemake rule, which pins the input and output paths.

Artifacts written into the Hydra run directory:

``observations.tudat``
    The subset collection.  A set whose observations are all selected is reused
    as it is, so its residuals and weights survive untouched.
``standard_frame.parquet``
    The frame restricted to the rows the subset holds, with
    ``observation_set_index`` remapped onto the subset's set order.  The two
    artifacts rebuild an :class:`~orbitdet.analysis.ObservationAccess` together.
"""

import logging
import os

import hydra
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tudatpy.estimation import observations as obs

from orbitdet.observations.subset import subset_observation_collection
from orbitdet.reproducibility import enforce_initialization, initialize
from orbitdet.utility import load_tudat_object, save_tudat_object

logger = logging.getLogger(__name__)

# Default artifact names, used when the config does not override them.
DEFAULT_OBSERVATIONS_NAME = "observations"
DEFAULT_STANDARD_FRAME_NAME = "standard_frame.parquet"


def _output_paths(cfg: DictConfig, output_dir: str) -> tuple[str, str]:
    """Resolve the two artifact paths from the config.

    ``output.observations`` and ``output.standard_frame`` name the files written
    into the Hydra run directory.  A trailing ``.tudat`` on the observations name
    is accepted and stripped, because TudatPy's ``save_to_binary`` appends that
    extension itself.
    """
    output_cfg = cfg.get("output") or {}
    observations_name = str(output_cfg.get("observations", DEFAULT_OBSERVATIONS_NAME))
    if observations_name.endswith(".tudat"):
        observations_name = observations_name[: -len(".tudat")]
    standard_frame_name = str(output_cfg.get("standard_frame", DEFAULT_STANDARD_FRAME_NAME))
    return (
        os.path.join(output_dir, observations_name),
        os.path.join(output_dir, standard_frame_name),
    )


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="subset_observation_collection",
)
@enforce_initialization
def main(cfg: DictConfig):
    output_dir = HydraConfig.get().runtime.output_dir

    initialize(cfg)

    logger.info("Loading observation collection from %s", cfg.observations)
    collection = load_tudat_object(obs.ObservationCollection, cfg.observations)
    logger.info(
        "Observation collection loaded with %d observation(s) in %d set(s).",
        len(collection.concatenated_times),
        len(collection.get_single_observation_sets()),
    )

    logger.info("Loading standard frame from %s", cfg.standard_frame)
    standard_frame = pd.read_parquet(cfg.standard_frame)

    subset, subset_frame = subset_observation_collection(
        collection, standard_frame, OmegaConf.select(cfg, "select")
    )

    observations_path, frame_path = _output_paths(cfg, output_dir)

    saved_path = save_tudat_object(subset, observations_path)
    logger.info("Subset observations saved to %s", saved_path)

    subset_frame.to_parquet(frame_path, index=False)
    logger.info("Subset standard frame saved to %s", frame_path)

    logger.info("subset_observation_collection stage completed.")


if __name__ == "__main__":
    main()
