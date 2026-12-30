"""Random and systematic error components of a residual series, one row per axis.

A source that samples its target several times within one *cluster* and revisits
it in later clusters splits the residual scatter into two parts:

``random``
    The scatter *within* a cluster, where the observing geometry is essentially
    fixed.  Reported as the pooled RMS of the residuals about each cluster's own
    mean, so slow cluster-to-cluster errors do not inflate it.
``systematic``
    The scatter *between* clusters.  Each cluster's mean is a low-noise estimate
    of that cluster's systematic offset, so the spread of the means is the
    systematic error.

The decomposition is basis-agnostic; ``basis`` decides which pair of components
it is applied to.  ``"scan"`` reports the along-scan ``AL`` / across-scan ``AC``
components, which is where a scanning instrument's errors are physically defined
(``AL`` is the precise direction, ``AC`` is coarse).  ``"radec"`` reports the
canonical ``(RA, Dec)`` components, which is the only option for a source that
records no scan angle - a ground-based or flyby dataset.  Mixing the two bases
averages a sub-mas axis with a ~mas one and hides the structure, so a study that
compares sources should pick one basis for all of them.

This is the tabular counterpart of the ``gaia_transit_error_components`` figure:
the figure shows the per-cluster structure, the table states the two numbers.
Both read :func:`orbitdet.analysis.transit.compute_transit_error_components`, so
they cannot disagree.

``by`` groups the rows by a standard-frame column, so a collection holding
several datasets reports one block per dataset rather than one pooled block.  The
decomposition is then run per group, which is the point: a pooled sample mixes
datasets with different cadences and different error budgets, and the systematic
term would describe the spread *between* datasets rather than within one.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import numpy as np
import pandas as pd

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.frames import analysis_frame
from orbitdet.analysis.tables.columns import source_label
from orbitdet.analysis.transit import (
    DEFAULT_TRANSIT_GAP_SECONDS,
    compute_transit_error_components,
)

logger = logging.getLogger(__name__)

__all__ = ["build_transit_components_frame"]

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

#: The two canonical ``(RA, Dec)`` axes, in output order, with their display names.
_RA_DEC_AXES: tuple[tuple[str, str], ...] = (
    ("al", r"$\alpha$"),
    ("ac", r"$\delta$"),
)

#: The bases the decomposition can be reported in.
_BASES = ("scan", "radec")


def build_transit_components_frame(
    access: ObservationAccess,
    basis: str = "scan",
    transit_gap_seconds: float = DEFAULT_TRANSIT_GAP_SECONDS,
    include_rejected: bool = False,
    to_unit: str = "mas",
    by: str | None = None,
    source_labels: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Tabulate the random and systematic error components of a residual series.

    One row per axis, with the number of observations and clusters the
    decomposition rests on and the two derived 1σ values.

    The decomposition itself is basis-agnostic: it splits the scatter into a
    within-cluster part (random) and a spread of the cluster means (systematic).
    ``basis`` decides which pair of components it is applied to.

    Parameters
    ----------
    access : ObservationAccess
        The access layer whose derived frame is read.
    basis : str
        ``"scan"`` (default) reports the along-scan / across-scan components,
        which is where a scanning instrument's errors are physically defined.
        ``"radec"`` reports the canonical ``(RA, Dec)`` components, which is the
        only option for a source that records no scan angle.  A ``"scan"``
        request raises when the collection carries no scan angle.
    transit_gap_seconds : float
        Epoch gap above which a new cluster starts.  Defaults to
        :data:`~orbitdet.analysis.transit.DEFAULT_TRANSIT_GAP_SECONDS` (30 min),
        which sits between the tens of seconds a Gaia transit spans and the
        ~106 min between successive transits.  A ground-based or flyby source
        clusters on a different scale and should override it.
    include_rejected : bool
        Whether rows removed by outlier rejection contribute.  Defaults to
        ``False``: the components describe the fit's input set.
    to_unit : str
        Reporting unit for the two sigma columns: ``"mas"`` (default),
        ``"arcsec"`` or ``"rad"``.  Gaia's along-scan errors are sub-mas, so
        arcseconds would round them to three leading zeros.
    by : str, optional
        Standard-frame column to group the rows by, so a collection holding
        several datasets reports one block of rows per dataset instead of one
        pooled block.  ``None`` (the default) pools every row.  The decomposition
        is then run per group, which is the point: a pooled sample mixes datasets
        with different cadences and different error budgets, and the systematic
        term would describe the spread between datasets rather than within one.
    source_labels : Mapping[str, str], optional
        Displayed name per group, keyed by the value of ``by``.  A group with no
        entry falls back to the first line of the frame's ``reference``, then to
        the group id.

    Returns
    -------
    pd.DataFrame
        One block of rows per group and axis, with the columns listed in
        :data:`COLUMNS`.

    Raises
    ------
    ValueError
        If ``to_unit`` or ``basis`` is unknown, if a ``"scan"`` request meets a
        collection with no scan angle, or if ``by`` names a column the frame does
        not carry.
    """
    if to_unit not in _UNIT_FACTOR:
        raise ValueError(f"Unknown unit '{to_unit}'; expected one of {sorted(_UNIT_FACTOR)}.")
    if basis not in _BASES:
        raise ValueError(f"Unknown basis '{basis}'; expected one of {_BASES}.")
    source_labels = dict(source_labels or {})

    frame = analysis_frame(access, unit=None, scan=basis == "scan", normalized=False)
    if basis == "scan":
        if "scan_angle" not in frame.columns or "residual_along_scan_rad" not in frame:
            raise ValueError(
                "The transit decomposition is requested in the scan frame, so a "
                "collection without scan angles cannot be summarised.  Set "
                "basis: radec for a source that records none."
            )
        frame = frame.loc[frame["scan_angle"].notna()]
    elif "residual_first_rad" not in frame.columns:
        raise ValueError("No observation with canonical residuals was found.")
    if not include_rejected and "rejected" in frame.columns:
        frame = frame.loc[~frame["rejected"].astype(bool)]
    if frame.empty:
        raise ValueError("No observation with residuals was found.")

    if by is None:
        groups = [("", frame)]
    else:
        if by not in frame.columns:
            raise ValueError(
                f"Grouping column '{by}' is not in the frame. Available: {sorted(frame.columns)}."
            )
        groups = [(str(key), group) for key, group in frame.groupby(by, dropna=False, sort=True)]

    axes = _AXES if basis == "scan" else _RA_DEC_AXES
    first_col, second_col = (
        ("residual_along_scan_rad", "residual_across_scan_rad")
        if basis == "scan"
        else ("residual_first_rad", "residual_second_rad")
    )
    factor = _UNIT_FACTOR[to_unit]

    records = []
    for group_id, group in groups:
        components = compute_transit_error_components(
            group["epoch_tdb"].to_numpy("float64"),
            group[first_col].to_numpy("float64"),
            group[second_col].to_numpy("float64"),
            gap_seconds=transit_gap_seconds,
        )
        for axis, label in axes:
            record = {}
            if by is not None:
                record["source"] = source_label(group_id, group, source_labels)
            record.update(
                {
                    "component": label,
                    "n_observations": int(components.epochs.size),
                    "n_transits": int(components.transit_epoch.size),
                    "random": float(getattr(components, f"random_sigma_{axis}")) * factor,
                    "systematic": float(getattr(components, f"systematic_sigma_{axis}")) * factor,
                }
            )
            records.append(record)

    return pd.DataFrame(records)
