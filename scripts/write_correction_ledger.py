"""Pipeline stage: record the correction vector each preprocessing step applied.

The standard frame keeps the source's own coordinates in ``first_value`` /
``second_value`` and the reoriented ones in ``ra_rad`` / ``dec_rad``, so the
precession correction is recoverable from the frame alone.  The corrections that
are applied *in place* are not: the gnomonic inverse happens inside the factory,
and Gaia's photocenter and light-deflection shifts are added to the archive table
before the frame is built.  Nothing downstream can tell what they were.

This stage recomputes them from the same ephemerides the ingestion used and writes
one row per observation and correction::

    row_index, correction, d_first_rad, d_second_rad

``row_index`` is the position in the standard frame, so the ledger joins to the
frame and to the residual frame by position.  The vectors are the shifts that
were *added* to the measurement, which is what makes the effect on a residual a
subtraction.

Why a ledger rather than a re-run per correction
------------------------------------------------
Every correction is an additive shift of the measured direction, and the residual
is ``observed - computed`` with ``computed`` independent of ``observed``.  So
``r_corrected = r_uncorrected + c``, and one ledger makes every correction's
effect on the residuals exactly recoverable.  Rebuilding the collection once per
correction would cost a full ingestion per row of the table and would still not
give a like-for-like comparison, because the outlier rejection would differ.

Runnable standalone::

    python scripts/write_correction_ledger.py \\
        standard_frame=results/prefit_residuals/combined/prefit/standard_frame.parquet

or as a Snakemake rule, which pins the input and output paths.

Artifacts written into the Hydra run directory:

``correction_ledger.parquet``
    The ledger.  A correction that was not applied contributes no rows, which is
    how the table distinguishes "not applied" from "applied with zero effect".
"""

import logging

import hydra
import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from tudatpy.astro.time_representation import iso_string_to_epoch_time_object

from orbitdet.data import KernelManager
from orbitdet.observations.helpers import add_observatory_to_SOB
from orbitdet.observations.standard_frames import _topocentric_body_direction
from orbitdet.preprocessing.frames import convert_radec_frame
from orbitdet.preprocessing.gnomonic import standard_to_relative_radec
from orbitdet.reproducibility import RuntimeContext, enforce_initialization, initialize
from orbitdet.simulation import get_environment

logger = logging.getLogger(__name__)

#: Name of the ledger artifact.
LEDGER_NAME = "correction_ledger.parquet"

#: Columns of the ledger, in order.
LEDGER_COLUMNS: tuple[str, ...] = (
    "row_index",
    "correction",
    "d_first_rad",
    "d_second_rad",
)


def _gnomonic_vectors(
    cfg: DictConfig,
    frame: pd.DataFrame,
    bodies,
) -> pd.DataFrame:
    """Recompute the gnomonic inverse for every tangent-plane row.

    The factory inverts the projection about the reference body's *topocentric*
    direction, expressed in the orientation the source's plate was reduced in,
    and then rotates the recovered direction and the tangent point together into
    the global frame.  The shift the projection itself contributes is the
    difference between the recovered offset and the raw standard coordinates -
    the rotation is the precession correction and is measured from the frame.

    Args:
        cfg: Run config, supplying ``global_frame_orientation``.
        frame: The standard frame.
        bodies: The environment, providing the ephemerides and the stations.

    Returns:
        A ledger fragment, empty when the frame holds no tangent-plane rows.
    """
    if "coordinate_kind" not in frame.columns:
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))

    rows = frame[frame["coordinate_kind"].astype(str) == "cartesian_xy"]
    if rows.empty:
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))

    global_frame = str(cfg.global_frame_orientation)
    fragments: list[pd.DataFrame] = []

    for (station, equinox, body), cluster in rows.groupby(
        ["observatory_code", "original_equinox", "relative_to_object"],
        dropna=False,
        sort=False,
    ):
        if not isinstance(body, str) or not body:
            logger.warning(
                "Correction ledger: %d tangent-plane row(s) name no reference body; "
                "their gnomonic correction is not recoverable.",
                len(cluster),
            )
            continue

        station_name = str(station).strip().zfill(3)
        add_observatory_to_SOB(cfg, bodies, station_name)

        epochs = cluster["epoch_tdb"].to_numpy("float64")
        tangent_ra, tangent_dec = _topocentric_body_direction(
            bodies, body, station_name, epochs
        )

        # The tangent point is computed in the global frame, so it has to be
        # carried back into the source's orientation before the projection is
        # inverted - exactly as the factory does it.
        tangent = convert_radec_frame(
            pd.DataFrame(
                {
                    "ra_deg": np.rad2deg(tangent_ra),
                    "dec_deg": np.rad2deg(tangent_dec),
                    "epoch_tdb": epochs,
                }
            ),
            "ra_deg",
            "dec_deg",
            input_frame=global_frame,
            output_frame=str(equinox),
            time_column="epoch_tdb",
        )
        ra0 = np.deg2rad(tangent["ra_deg"].to_numpy("float64"))
        dec0 = np.deg2rad(tangent["dec_deg"].to_numpy("float64"))

        xi = cluster["first_value"].to_numpy("float64")
        eta = cluster["second_value"].to_numpy("float64")
        delta_ra, delta_dec = standard_to_relative_radec(xi, eta, ra0, dec0)

        fragments.append(
            pd.DataFrame(
                {
                    "row_index": cluster.index.to_numpy("int64"),
                    "correction": "gnomonic",
                    "d_first_rad": delta_ra - xi,
                    "d_second_rad": delta_dec - eta,
                }
            )
        )

    if not fragments:
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))
    return pd.concat(fragments, ignore_index=True)


def _gaia_vectors(cfg: DictConfig, frame: pd.DataFrame, bodies) -> pd.DataFrame:
    """Recompute the Gaia photocenter and light-deflection shifts.

    Both are applied in place to the archive table before the frame is built, so
    the frame holds only the corrected values.  Recomputing them needs the
    archived Gaia state vectors, which the frame does not carry; they are
    re-read from the archive (cached for a week) and joined on the epoch.

    Args:
        cfg: Run config, supplying the Gaia dataset config.
        frame: The standard frame.
        bodies: The environment, providing the ephemerides.

    Returns:
        A ledger fragment, empty when the frame holds no Gaia rows.
    """
    from orbitdet.data.gaia import GaiaQuery
    from orbitdet.preprocessing.corrections.light_deflection import (
        relativistic_light_deflection,
    )
    from orbitdet.preprocessing.corrections.photocenter import photocenter_offset_spherical

    dataset_cfg = cfg.get("datasets", {}).get("gaia")
    if dataset_cfg is None:
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))

    rows = frame[frame["data_source"].astype(str) == "gaia_archive"]
    if rows.empty:
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))

    target = str(dataset_cfg.get("target") or "Triton")
    diameter = float(dataset_cfg.get("diameter", 0.0) or 0.0)
    correct_photocenter = bool(dataset_cfg.get("correct_photocenter", False))
    light_deflection = dataset_cfg.get("light_deflection", ("Sun",))
    if isinstance(light_deflection, str):
        light_deflection = [light_deflection] if light_deflection.strip() else []
    else:
        light_deflection = list(light_deflection or [])

    query = GaiaQuery()
    query.retrieve_data(
        source_ids=list(dataset_cfg.get("source_ids") or []),
        filter_outcomes=bool(dataset_cfg.get("filter_outcomes", True)),
    )
    table = query.observation_table

    # The corrections are computed on the archive table, whose rows are the ones
    # the frame was built from.  Joining on the epoch is what keeps the two in
    # step without re-deriving the frame's own row order.
    table = table.reset_index(drop=True)
    epochs = rows["epoch_tdb"].to_numpy("float64")
    archive_epochs = table["epoch"].to_numpy("float64")
    positions = np.searchsorted(archive_epochs, epochs)
    positions = np.clip(positions, 0, max(len(archive_epochs) - 1, 0))
    matched = np.isclose(archive_epochs[positions], epochs, rtol=0.0, atol=1e-6)
    if not matched.all():
        logger.warning(
            "Correction ledger: %d of %d Gaia row(s) have no archive row at their "
            "epoch; their corrections are not recoverable.",
            int((~matched).sum()),
            len(epochs),
        )

    selected = table.iloc[positions[matched]].reset_index(drop=True)
    row_index = rows.index.to_numpy("int64")[matched]
    if selected.empty:
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))

    fragments: list[pd.DataFrame] = []
    if correct_photocenter and diameter > 0.0:
        vectors = photocenter_offset_spherical(target, selected, bodies, diameter)
        fragments.append(
            pd.DataFrame(
                {
                    "row_index": row_index,
                    "correction": "photocenter",
                    "d_first_rad": vectors[:, 0],
                    "d_second_rad": vectors[:, 1],
                }
            )
        )
    if light_deflection:
        vectors = relativistic_light_deflection(target, selected, bodies, light_deflection)
        fragments.append(
            pd.DataFrame(
                {
                    "row_index": row_index,
                    "correction": "light_deflection",
                    "d_first_rad": vectors[:, 0],
                    "d_second_rad": vectors[:, 1],
                }
            )
        )

    if not fragments:
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))
    return pd.concat(fragments, ignore_index=True)


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="write_correction_ledger",
)
@enforce_initialization
def main(cfg: DictConfig):
    output_dir = HydraConfig.get().runtime.output_dir

    ctx: RuntimeContext = initialize(cfg)
    ctx.start_epoch = iso_string_to_epoch_time_object(cfg.start_date)
    ctx.end_epoch = iso_string_to_epoch_time_object(cfg.end_date)
    ctx.initial_epoch = iso_string_to_epoch_time_object(cfg.initial_epoch)

    logger.info("Loading kernels...")
    km: KernelManager = KernelManager(cfg)
    km.download_all_kernels()
    km.furnish()
    km.download_all_data_files()

    bodies = get_environment(cfg, ctx)
    logger.info("Environment built.")

    frame = pd.read_parquet(cfg.standard_frame).reset_index(drop=True)
    logger.info("Standard frame loaded: %d row(s).", len(frame))

    fragments = [
        _gnomonic_vectors(cfg, frame, bodies),
        _gaia_vectors(cfg, frame, bodies),
    ]
    ledger = pd.concat(
        [fragment for fragment in fragments if not fragment.empty],
        ignore_index=True,
    )
    if ledger.empty:
        ledger = pd.DataFrame(columns=list(LEDGER_COLUMNS))

    path = f"{output_dir}/{LEDGER_NAME}"
    ledger.to_parquet(path, index=False)
    logger.info(
        "Correction ledger written to %s: %d row(s) across %d correction(s).",
        path,
        len(ledger),
        ledger["correction"].nunique() if not ledger.empty else 0,
    )


if __name__ == "__main__":
    main()
