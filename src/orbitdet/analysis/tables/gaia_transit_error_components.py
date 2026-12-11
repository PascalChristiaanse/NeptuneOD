"""Gaia random and systematic error components, one row per scan-frame axis.

Gaia samples a source several times within one transit and revisits it in later
transits, which splits the residual scatter into two parts:

``random``
    The scatter *within* a transit, where the observing geometry is essentially
    fixed.  Reported as the pooled RMS of the residuals about each transit's own
    mean, so slow transit-to-transit errors do not inflate it.
``systematic``
    The scatter *between* transits.  Each transit's mean is a low-noise estimate
    of that transit's systematic offset, so the spread of the transit means is
    the systematic error.

Both are computed in the Gaia scan frame (along-scan ``AL`` / across-scan
``AC``), which is where Gaia's errors are physically defined: ``AL`` is the
precise direction, ``AC`` is coarse.  Mixing the two into RA/Dec would average a
sub-mas axis with a ~mas axis and hide the structure.

This is the tabular counterpart of the ``gaia_transit_error_components`` figure:
the figure shows the per-transit structure, the table states the two numbers.
Both read :func:`orbitdet.analysis.transit.compute_transit_error_components`, so
they cannot disagree.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.frames import analysis_frame
from orbitdet.analysis.tables.base import Table
from orbitdet.analysis.transit import (
    DEFAULT_TRANSIT_GAP_SECONDS,
    compute_transit_error_components,
)

logger = logging.getLogger(__name__)

__all__ = ["GaiaTransitErrorComponentsTable"]

#: Reporting units and the factor that converts radians into them.
_UNIT_FACTOR: dict[str, float] = {
    "rad": 1.0,
    "arcsec": np.rad2deg(1.0) * 3600.0,
    "mas": np.rad2deg(1.0) * 3600.0 * 1e3,
}

#: Columns the table derives, in output order.
COLUMNS: tuple[str, ...] = (
    "component",
    "n_observations",
    "n_transits",
    "random",
    "systematic",
)

#: The two scan-frame axes, in output order, with their display names.
_AXES: tuple[tuple[str, str], ...] = (
    ("al", "Along-scan"),
    ("ac", "Across-scan"),
)


def _scan_frame_residuals(
    access: ObservationAccess, include_rejected: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(epochs, al, ac)`` in the scan frame, read from the analysis frame.

    The scan-frame rotation is already applied by
    :func:`orbitdet.analysis.frames.analysis_frame`, so this only selects the
    rows that carry a finite scan angle and returns the rotated columns.  Returns
    ``None`` when no row has a scan angle (a non-scanning source).
    """
    frame = analysis_frame(access, unit=None, scan=True, normalized=False)
    al_col = "residual_along_scan_rad"
    ac_col = "residual_across_scan_rad"
    if "scan_angle" not in frame.columns or al_col not in frame.columns:
        logger.debug("No scan angles in the frame; skipping transit error components.")
        return None
    frame = frame.loc[frame["scan_angle"].notna()]
    if not include_rejected and "rejected" in frame.columns:
        frame = frame.loc[~frame["rejected"].astype(bool)]
    if frame.empty:
        return None
    epochs = frame["epoch_tdb"].to_numpy("float64")
    al = frame[al_col].to_numpy("float64")
    ac = frame[ac_col].to_numpy("float64")
    return epochs, al, ac


class GaiaTransitErrorComponentsTable(Table):
    """Tabulate the Gaia random and systematic error components.

    One row per scan-frame axis (along-scan, across-scan), with the number of
    observations and transits the decomposition rests on and the two derived 1σ
    values.

    Parameters
    ----------
    access : ObservationAccess
        The access layer whose derived frame is read.  Only rows carrying a scan
        angle contribute; a collection without one raises, because the scan frame
        is where Gaia's errors are defined.
    transit_gap_seconds : float
        Epoch gap above which a new transit starts.  Defaults to
        :data:`~orbitdet.analysis.transit.DEFAULT_TRANSIT_GAP_SECONDS` (30 min),
        which sits between the tens of seconds a transit spans and the ~106 min
        between successive transits.
    include_rejected : bool
        Whether rows removed by outlier rejection contribute.  Defaults to
        ``False``: the components describe the fit's input set.
    to_unit : str
        Reporting unit for the two sigma columns: ``"mas"`` (default),
        ``"arcsec"`` or ``"rad"``.  Gaia's along-scan errors are sub-mas, so
        arcseconds would round them to three leading zeros.
    name : str, optional
        Base name for the published files.  Defaults to
        ``gaia_transit_error_components``.

    Raises
    ------
    ValueError
        If ``to_unit`` is unknown, or the collection carries no scan angle.
    """

    def __init__(
        self,
        access: ObservationAccess,
        transit_gap_seconds: float = DEFAULT_TRANSIT_GAP_SECONDS,
        include_rejected: bool = False,
        to_unit: str = "mas",
        name: str | None = None,
    ):
        super().__init__(name or "gaia_transit_error_components")
        if to_unit not in _UNIT_FACTOR:
            raise ValueError(f"Unknown unit '{to_unit}'; expected one of {sorted(_UNIT_FACTOR)}.")
        self.access = access
        self.transit_gap_seconds = float(transit_gap_seconds)
        self.include_rejected = bool(include_rejected)
        self.to_unit = to_unit

    def _build(self) -> pd.DataFrame:
        """Build the table, one row per scan-frame axis."""
        at_scan = _scan_frame_residuals(self.access, self.include_rejected)
        if at_scan is None:
            raise ValueError(
                "GaiaTransitErrorComponentsTable: no observation with a scan angle "
                "and residuals was found.  The transit decomposition is defined in "
                "the scan frame, so a collection without scan angles cannot be "
                "summarised."
            )
        epochs, al, ac = at_scan

        components = compute_transit_error_components(
            epochs, al, ac, gap_seconds=self.transit_gap_seconds
        )
        factor = _UNIT_FACTOR[self.to_unit]

        records = []
        for axis, label in _AXES:
            random_sigma = getattr(components, f"random_sigma_{axis}")
            systematic_sigma = getattr(components, f"systematic_sigma_{axis}")
            records.append(
                {
                    "component": label,
                    "n_observations": int(components.epochs.size),
                    "n_transits": int(components.transit_epoch.size),
                    "random": float(random_sigma) * factor,
                    "systematic": float(systematic_sigma) * factor,
                }
            )

        return pd.DataFrame(records)
