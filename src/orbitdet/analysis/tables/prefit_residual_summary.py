"""Pre-fit residual summary table, one row per source.

The layout is the one the Triton astrometry literature uses: for each source, the
number of observations, the mean and the RMS of each coordinate component, side
by side::

    Source                          No.   Type        mean    rms   No.   Type   mean    rms
    Veiga et al. (1996)              51   da cos d   0.012  0.080    51   dd    -0.004  0.046
    Veiga & Vieira Martins (1996)   422   da cos d  -0.021  0.099   422   dd     0.007  0.138

The two halves are the first and second residual component.  Their labels come
from the frame's ``coordinate_kind``, so a RA/Dec dataset is labelled
``da cos d`` / ``dd`` and a Cartesian one ``dx`` / ``dy`` rather than calling
everything RA/Dec.

The mean is the signed mean residual in the reporting unit, so it shows the
systematic offset the RMS alone hides: a source whose residuals scatter by 0.1"
about a 0.05" offset has the same RMS as one that scatters by 0.1" about zero,
and only the mean tells them apart.

The Ljung-Box score ``Q`` tests whether the normalized residuals ``r / sigma``
are white.  The sigma is the one the collection carries, i.e. the uncertainty the
catalogue reports, so the score asks whether the residuals are consistent with
the *reported* errors rather than with a weighting scheme chosen after seeing
them.  ``Q`` is invariant to a global rescaling of the sigmas but not to a
per-observation one, so the choice of sigma is part of the statistic.

Source names
------------
The frame's ``reference`` column carries the full bibliographic record, whose
first line is the author-year citation (``"Veiga C.H., Vieira Martins R.
(1996)"``).  That first line is the default label.  A config can override any
source with ``source_labels``, which is how a long author list becomes
``"Veiga et al. (1996)"``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.statistics import (
    DEFAULT_LJUNG_BOX_LAGS,
    interleaved_normalized_residuals,
    ljung_box,
    normalized_residuals,
)
from orbitdet.analysis.tables.base import Table, source_label

logger = logging.getLogger(__name__)

__all__ = ["PrefitResidualSummaryTable", "component_labels"]

#: Reporting units and the factor that converts radians into them.
_UNIT_FACTOR: dict[str, float] = {
    "rad": 1.0,
    "arcsec": np.rad2deg(1.0) * 3600.0,
    "mas": np.rad2deg(1.0) * 3600.0 * 1e3,
}

#: Columns the table derives, in output order.
COLUMNS: tuple[str, ...] = (
    "source",
    "n_first",
    "type_first",
    "mean_first",
    "rms_first",
    "n_second",
    "type_second",
    "mean_second",
    "rms_second",
    "ljung_box",
)


def component_labels(coordinate_kind: str, observation_type: str = "absolute") -> tuple[str, str]:
    """Return the LaTeX labels of the two residual components.

    Two independent frame columns decide the label:

    ``coordinate_kind``
        *what* the two numbers are - right ascension and declination, tangent-plane
        X/Y, or a position angle and separation.
    ``observation_type``
        *whether* they are absolute coordinates or offsets from a reference body.
        An absolute RA/Dec observation is a position, so its residual is
        ``alpha_obs - alpha_calc`` and the label is ``alpha`` / ``delta``.  A
        relative observation is already an offset, so its residual is a
        difference of differences and the label is ``Delta alpha`` /
        ``Delta delta``.

    Parameters
    ----------
    coordinate_kind : str
        The frame's ``coordinate_kind`` value (``"ra_dec"``,
        ``"cartesian_xy"``, ...).
    observation_type : str
        The frame's ``observation_type`` value (``"absolute"`` or
        ``"relative"``).

    Returns
    -------
    tuple[str, str]
        ``(first_label, second_label)``.  Unknown kinds fall back to a generic
        ``component 1`` / ``component 2``.
    """
    kind = str(coordinate_kind).lower()
    relative = str(observation_type).lower() == "relative"

    if "ra_dec" in kind:
        # The pipeline's residuals are in *raw* (alpha, delta): the observable is
        # built from true right ascension, so the first component is d(alpha),
        # not d(alpha)cos(delta).  Labelling it d(alpha)cos(delta) would claim a
        # de-projection the numbers do not carry.
        if relative:
            return (r"$\Delta\alpha$", r"$\Delta\delta$")
        return (r"$\alpha$", r"$\delta$")
    if "cartesian" in kind:
        # A tangent-plane X/Y offset is already a difference, so it keeps the
        # Delta whether the observation is absolute or relative.
        return (r"$\Delta x$", r"$\Delta y$")
    if "position_angle" in kind:
        return (r"$\Delta\rho$", r"$\Delta\theta$")
    return ("component 1", "component 2")


def _rms(values: np.ndarray) -> float:
    """Root-mean-square of the finite values, NaN when there are none."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(finite**2)))


def _mean(values: np.ndarray) -> float:
    """Mean of the finite values, NaN when there are none."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


class PrefitResidualSummaryTable(Table):
    """Summarise the pre-fit residuals of several sources in one table.

    Parameters
    ----------
    sources : Mapping[str, ObservationAccess]
        Label to access layer, in the order the rows should appear.  The label is
        only used as a fallback when the frame carries no ``reference``.
    by : Sequence[str]
        Grouping columns within each source.  Defaults to
        ``("source_set_id",)``, which gives one row per dataset; a source that
        spans several datasets therefore contributes several rows.
    source_labels : Mapping[str, str], optional
        Overrides for the displayed source name, keyed by the value of the first
        grouping column.  Use this to shorten a long author list.
    component_labels : tuple[str, str], optional
        Overrides for the two component labels.  By default they come from each
        group's ``coordinate_kind``, so a Cartesian dataset is labelled
        ``dx`` / ``dy``.  A CCD X/Y offset is a tangent-plane offset, i.e. the
        same quantity as ``da`` / ``dd``, so a table that wants one consistent
        pair of labels for every source sets them here.

        Note that the pipeline's residuals are in **raw** ``(alpha, delta)``, not
        de-projected ``(alpha cos delta, delta)``: the observable is built from
        true right ascension.  A label of ``da cos d`` would therefore be wrong
        unless the values were de-projected first, which this table does not do.
    to_unit : str
        Reporting unit for the RMS columns: ``"arcsec"`` (default), ``"mas"`` or
        ``"rad"``.
    lags : int
        Lags the Ljung-Box statistic sums over.  Defaults to
        :data:`~orbitdet.analysis.statistics.DEFAULT_LJUNG_BOX_LAGS`.
    name : str, optional
        Base name for the published files.  Defaults to
        ``prefit_residual_summary``.

    Raises
    ------
    ValueError
        If ``to_unit`` is unknown, or a grouping column is absent from a frame.
    """

    def __init__(
        self,
        sources: Mapping[str, ObservationAccess],
        by: Sequence[str] = ("source_set_id",),
        source_labels: Mapping[str, str] | None = None,
        component_labels: tuple[str, str] | None = None,
        to_unit: str = "arcsec",
        lags: int = DEFAULT_LJUNG_BOX_LAGS,
        name: str | None = None,
    ):
        super().__init__(name or "prefit_residual_summary")
        if to_unit not in _UNIT_FACTOR:
            raise ValueError(f"Unknown unit '{to_unit}'; expected one of {sorted(_UNIT_FACTOR)}.")
        self.sources = dict(sources)
        self.by = tuple(by)
        self.source_labels = dict(source_labels or {})
        self.component_labels = tuple(component_labels) if component_labels else None
        self.to_unit = to_unit
        self.lags = int(lags)

    def _build(self) -> pd.DataFrame:
        """Build the summary table, one row per source group."""
        factor = _UNIT_FACTOR[self.to_unit]
        keys = list(self.by)
        records: list[dict] = []

        for label, access in self.sources.items():
            # Only the fit's input set: a rejected observation is not part of the
            # pre-fit statistics the table reports.
            #
            # ``accepted()`` is only meaningful when the collection has had
            # rejection applied.  A collection straight from the collection stage
            # carries no ``rejected`` flag at all, so ``accepted()`` silently
            # returns every row - including the outliers the fit discarded - and
            # the table would report pre-rejection statistics while claiming to
            # describe the fit's input.  That is a silent 4x error on a source
            # with a handful of bad points, so it is refused rather than warned.
            if "rejected" not in access.frame.columns:
                raise ValueError(
                    f"PrefitResidualSummaryTable: source '{label}' has no 'rejected' "
                    "column, so the accepted set cannot be identified.  Build the "
                    "access layer from the pre-rejection collection and mark it "
                    "against the post-rejection one the outlier-rejection stage "
                    "writes."
                )
            frame = access.accepted()
            if frame.empty:
                logger.warning("PrefitResidualSummaryTable: source '%s' is empty.", label)
                continue

            # The Ljung-Box score is computed on the normalized residuals, so the
            # sigma the collection carries is added once for the whole frame.
            frame = normalized_residuals(frame)

            missing = [column for column in keys if column not in frame.columns]
            if missing:
                raise ValueError(
                    f"PrefitResidualSummaryTable: grouping column(s) {missing} are "
                    f"not in the frame of source '{label}'. "
                    f"Available: {sorted(frame.columns)}."
                )

            for key, group in frame.groupby(keys, dropna=False, sort=True):
                key_values = key if isinstance(key, tuple) else (key,)
                group_id = str(key_values[0])

                q_statistic, _ = ljung_box(interleaved_normalized_residuals(group), lags=self.lags)

                record: dict = {
                    "source": self._source_name(group_id, group, label),
                    "n_first": int(len(group)),
                    "mean_first": _mean(
                        group["residual_first_rad"].to_numpy("float64") * factor
                    ),
                    "rms_first": _rms(group["residual_first_rad"].to_numpy("float64") * factor),
                    "n_second": int(len(group)),
                    "mean_second": _mean(
                        group["residual_second_rad"].to_numpy("float64") * factor
                    ),
                    "rms_second": _rms(group["residual_second_rad"].to_numpy("float64") * factor),
                    "ljung_box": q_statistic,
                }

                kinds = (
                    group["coordinate_kind"].dropna().unique() if "coordinate_kind" in group else []
                )
                if len(kinds) > 1:
                    logger.warning(
                        "PrefitResidualSummaryTable: '%s' spans several coordinate "
                        "kinds %s; labelling with the first.",
                        group_id,
                        sorted(str(k) for k in kinds),
                    )
                types = (
                    group["observation_type"].dropna().unique()
                    if "observation_type" in group
                    else []
                )
                if len(types) > 1:
                    logger.warning(
                        "PrefitResidualSummaryTable: '%s' spans several observation "
                        "types %s; labelling with the first.",
                        group_id,
                        sorted(str(t) for t in types),
                    )
                if self.component_labels is not None:
                    first_label, second_label = self.component_labels
                else:
                    first_label, second_label = component_labels(
                        kinds[0] if len(kinds) else "",
                        types[0] if len(types) else "absolute",
                    )
                record["type_first"] = first_label
                record["type_second"] = second_label

                records.append(record)

        result = pd.DataFrame(records)
        if result.empty:
            return result

        # A totals row, so the reader does not have to add up the counts.
        total = {column: "" for column in result.columns}
        total["source"] = "Total"
        total["n_first"] = int(result["n_first"].sum())
        total["n_second"] = int(result["n_second"].sum())
        total["mean_first"] = _mean(
            np.concatenate(
                [
                    access.accepted()["residual_first_rad"].to_numpy("float64") * factor
                    for access in self.sources.values()
                ]
            )
        )
        total["mean_second"] = _mean(
            np.concatenate(
                [
                    access.accepted()["residual_second_rad"].to_numpy("float64") * factor
                    for access in self.sources.values()
                ]
            )
        )
        total["rms_first"] = _rms(
            np.concatenate(
                [
                    access.accepted()["residual_first_rad"].to_numpy("float64") * factor
                    for access in self.sources.values()
                ]
            )
        )
        total["rms_second"] = _rms(
            np.concatenate(
                [
                    access.accepted()["residual_second_rad"].to_numpy("float64") * factor
                    for access in self.sources.values()
                ]
            )
        )
        # Pooling several instruments into one epoch-ordered series is not a
        # white-noise test of anything, so the total reports no score.
        total["ljung_box"] = float("nan")
        return pd.concat([result, pd.DataFrame([total])], ignore_index=True)

    def _source_name(self, group_id: str, group: pd.DataFrame, fallback: str) -> str:
        """Resolve the displayed source name for one group.

        Precedence: an explicit ``source_labels`` override, then the parsed
        ``reference_key``, then ``reference_citation``, then the first line of
        the frame's ``reference``, then the group id, then the source label.
        """
        return source_label(group_id, group, self.source_labels) or fallback
