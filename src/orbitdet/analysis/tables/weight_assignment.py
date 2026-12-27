"""Weight-assignment tables for a weighting sensitivity study.

A weighting sensitivity study asks what the choice of weighting scheme changes.
The goodness-of-fit table answers it from the fit's residuals; these tables
answer it from the weights themselves - the sigma each strategy assigned to each
observation - and carry the two scores that say whether those sigmas were
honest.

Why the access layer and not the weights report
-----------------------------------------------
``observation_weights.csv`` records the diagonal weight per component, so
``1 / sqrt(w)`` is the sigma only when the weight matrix is diagonal.  A
block-diagonal matrix - the Gaia transit covariance - carries correlations the
diagonal ignores, and the marginal sigma is ``sqrt(diag(W^-1))``, which the
access layer derives and the report cannot.  Reading the collection keeps the
table correct for every strategy, not just the diagonal ones.

``n_weights``
-------------
The number of distinct ``(weight_first, weight_second)`` pairs in a group: how
many sigmas the strategy actually assigned there.  It is what makes the schemes
legible.  A per-file scheme assigns one sigma per file, so a source's row shows
one; a per-timeframe scheme assigns one per night, so the same row shows the
number of nights.  Two schemes can agree on the median sigma and disagree by two
orders of magnitude on this count.

``reduced_chi2`` and ``ljung_box``
----------------------------------
The two scores that say whether the sigmas were honest.  A scheme that assigns
honest sigmas gives ``chi2 / nu ~ 1``; a scheme that inflates them to absorb
correlated error passes that test and fails the Ljung-Box one, which is why the
two are reported together.  ``chi2`` is the exact ``r^T W r`` per set, so a
block-diagonal weight matrix contributes its correlations.  ``ljung_box`` is
computed on the whitened residuals ``L^T r``, not on ``r / sigma``: whitening is
the general normalization and the marginal one is its diagonal special case, so
a scheme whose weight matrix is correlated within a pass does not have its own
correlation structure measured as autocorrelation.

The residuals are the fit's, not the collection's: the collection the estimation
stage saved carries the *pre-fit* residuals, so the output's are written back
onto it first.  That is also why these tables need the estimation output.

Scope
-----
``select`` in the table config is the pandas query that scopes the rows, so a
study of the ground-based scheme scores only the ground-based observations.  The
rows the fit rejected are dropped: they carry no weight the fit used.

Example
-------
::

    from orbitdet.analysis.tables import WeightAssignmentTable, WeightOverviewTable

    per_source = WeightAssignmentTable(output, collection, frame, select="data_source == 'nsdb'")
    overview = WeightOverviewTable({"id": output_a}, {"id": collection_a}, frame)
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.frames import analysis_frame
from orbitdet.analysis.statistics import DEFAULT_LJUNG_BOX_LAGS, ljung_box
from orbitdet.analysis.tables.base import Table, source_label
from orbitdet.analysis.tables.weight_summary import _UNIT_FACTOR
from orbitdet.analysis.weight_calibration import (
    chi2_by_set,
    whitened_residuals_for,
    write_residuals,
)

if TYPE_CHECKING:  # pragma: no cover - import for annotations only
    from tudatpy.estimation import estimation_analysis as est_an
    from tudatpy.estimation import observations as obs

logger = logging.getLogger(__name__)

__all__ = [
    "WeightAssignmentTable",
    "WeightOverviewTable",
    "build_weight_assignment_frame",
    "build_weight_overview_frame",
    "COLUMNS",
    "OVERVIEW_COLUMNS",
]

#: Columns the per-source table derives, in output order.
COLUMNS: tuple[str, ...] = (
    "source",
    "n_observations",
    "n_weights",
    "sigma_first_min",
    "sigma_first_median",
    "sigma_first_max",
    "sigma_second_min",
    "sigma_second_median",
    "sigma_second_max",
    "reduced_chi2",
    "ljung_box",
)

#: Columns the overview derives, in output order.  One row per strategy, so the
#: source label is replaced by the strategy label and the source count.
OVERVIEW_COLUMNS: tuple[str, ...] = (
    "strategy",
    "n_observations",
    "n_sources",
    "n_weights",
    "sigma_first_min",
    "sigma_first_median",
    "sigma_first_max",
    "sigma_second_min",
    "sigma_second_median",
    "sigma_second_max",
    "reduced_chi2",
    "ljung_box",
)


class WeightAssignmentTable(Table):
    """The sigma one strategy assigned, one row per group.

    Parameters
    ----------
    output : est_an.EstimationOutput
        The fit whose residuals are scored.  Its residuals are written back onto
        the collection, because the collection the estimation stage saved carries
        the *pre-fit* ones.
    observations : obs.ObservationCollection
        The *filtered* collection the fit was run against, so its sets carry the
        weights the strategy applied.
    standard_frame : pd.DataFrame
        The frame the collection was built from, supplying the provenance columns
        ``select`` queries.
    by : str
        Grouping column.  Defaults to ``"source_set_id"``, one row per academic
        source.
    select : str, optional
        A pandas query scoping the tabulated rows.  Defaults to every row.
    to_unit : str
        Reporting unit for the sigma columns: ``"arcsec"`` (default), ``"mas"``
        or ``"rad"``.
    source_labels : Mapping[str, str], optional
        Display label per ``source_set_id``.  A key with no entry is shown as-is.
    lags : int
        Lags for the Ljung-Box test.
    name : str, optional
        Base name for the published files.
    writers : Mapping[str, LatexTableWriter], optional
        LaTeX renderers keyed by style name.
    """

    def __init__(
        self,
        output: est_an.EstimationOutput,
        observations: obs.ObservationCollection,
        standard_frame: pd.DataFrame,
        by: str = "source_set_id",
        select: str | None = None,
        to_unit: str = "arcsec",
        source_labels: Mapping[str, str] | None = None,
        lags: int = DEFAULT_LJUNG_BOX_LAGS,
        name: str | None = None,
        writers=None,
    ):
        super().__init__(name or "weights_by_source", writers=writers)
        self.output = output
        self.observations = observations
        self.standard_frame = standard_frame
        self.by = by
        self.select = select
        self.to_unit = to_unit
        self.source_labels = dict(source_labels or {})
        self.lags = int(lags)

    def _build(self) -> pd.DataFrame:
        return build_weight_assignment_frame(
            self.output,
            self.observations,
            self.standard_frame,
            by=self.by,
            select=self.select,
            to_unit=self.to_unit,
            source_labels=self.source_labels,
            lags=self.lags,
        )


class WeightOverviewTable(Table):
    """The sigma each strategy assigned, one row per strategy.

    Parameters
    ----------
    outputs : Mapping[str, est_an.EstimationOutput]
        Strategy label to estimation output, in the order the rows should appear.
    collections : Mapping[str, obs.ObservationCollection]
        Strategy label to that strategy's *filtered* collection, keyed the same
        way.
    standard_frame : pd.DataFrame
        The frame the collections were built from.
    select : str, optional
        A pandas query scoping the tabulated rows.
    to_unit : str
        Reporting unit for the sigma columns.
    labels : Mapping[str, str], optional
        Display label per strategy key.  A key with no entry is shown as-is.
    lags : int
        Lags for the Ljung-Box test.
    name : str, optional
        Base name for the published files.
    writers : Mapping[str, LatexTableWriter], optional
        LaTeX renderers keyed by style name.
    """

    def __init__(
        self,
        outputs: Mapping[str, est_an.EstimationOutput],
        collections: Mapping[str, obs.ObservationCollection],
        standard_frame: pd.DataFrame,
        select: str | None = None,
        to_unit: str = "arcsec",
        labels: Mapping[str, str] | None = None,
        lags: int = DEFAULT_LJUNG_BOX_LAGS,
        name: str | None = None,
        writers=None,
    ):
        super().__init__(name or "weights_overview", writers=writers)
        self.outputs = dict(outputs)
        self.collections = dict(collections)
        self.standard_frame = standard_frame
        self.select = select
        self.to_unit = to_unit
        self.labels = dict(labels or {})
        self.lags = int(lags)

    def _build(self) -> pd.DataFrame:
        return build_weight_overview_frame(
            self.outputs,
            self.collections,
            self.standard_frame,
            select=self.select,
            to_unit=self.to_unit,
            labels=self.labels,
            lags=self.lags,
        )


def build_weight_assignment_frame(
    output: est_an.EstimationOutput,
    observations: obs.ObservationCollection,
    standard_frame: pd.DataFrame,
    by: str = "source_set_id",
    select: str | None = None,
    to_unit: str = "arcsec",
    source_labels: Mapping[str, str] | None = None,
    lags: int = DEFAULT_LJUNG_BOX_LAGS,
) -> pd.DataFrame:
    """Build the per-group weight-assignment dataframe.

    Parameters
    ----------
    output : est_an.EstimationOutput
        The fit whose residuals are scored.
    observations : obs.ObservationCollection
        The filtered collection the fit was run against.
    standard_frame : pd.DataFrame
        The frame the collection was built from.
    by : str
        Grouping column.
    select : str, optional
        A pandas query scoping the tabulated rows.
    to_unit : str
        Reporting unit for the sigma columns.
    source_labels : Mapping[str, str], optional
        Display label per group key.
    lags : int
        Lags for the Ljung-Box test.

    Returns
    -------
    pd.DataFrame
        One row per group, with the columns listed in :data:`COLUMNS`.
    """
    factor = _unit_factor(to_unit)
    chi2_per_set, _ = chi2_by_set(output, observations, standard_frame, select=select)
    frame = _weighted_frame(output, observations, standard_frame, select)
    if frame.empty:
        return pd.DataFrame(columns=list(COLUMNS))

    if by not in frame.columns:
        raise ValueError(
            f"WeightAssignmentTable: grouping column '{by}' is not in the frame. "
            f"Available: {sorted(frame.columns)}."
        )

    labels = dict(source_labels or {})
    rows = []
    for key, group in frame.groupby(by, sort=True, dropna=False):
        row = {"source": source_label(str(key), group, labels)}
        row.update(_sigma_summary(group, factor))
        row.update(
            _scores(
                group,
                chi2_per_set,
                lags,
                whitened=whitened_residuals_for(
                    output, observations, standard_frame, group.index, select=select
                ),
            )
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=list(COLUMNS))


def build_weight_overview_frame(
    outputs: Mapping[str, est_an.EstimationOutput],
    collections: Mapping[str, obs.ObservationCollection],
    standard_frame: pd.DataFrame,
    select: str | None = None,
    to_unit: str = "arcsec",
    labels: Mapping[str, str] | None = None,
    lags: int = DEFAULT_LJUNG_BOX_LAGS,
) -> pd.DataFrame:
    """Build the per-strategy weight-assignment dataframe.

    Parameters
    ----------
    outputs : Mapping[str, est_an.EstimationOutput]
        Strategy label to estimation output, in row order.
    collections : Mapping[str, obs.ObservationCollection]
        Strategy label to that strategy's filtered collection.
    standard_frame : pd.DataFrame
        The frame the collections were built from.
    select : str, optional
        A pandas query scoping the tabulated rows.
    to_unit : str
        Reporting unit for the sigma columns.
    labels : Mapping[str, str], optional
        Display label per strategy key.
    lags : int
        Lags for the Ljung-Box test.

    Returns
    -------
    pd.DataFrame
        One row per strategy, with the columns listed in
        :data:`OVERVIEW_COLUMNS`.
    """
    factor = _unit_factor(to_unit)
    labels = dict(labels or {})
    rows = []
    for key, output in outputs.items():
        observations = collections[key]
        chi2_per_set, _ = chi2_by_set(output, observations, standard_frame, select=select)
        frame = _weighted_frame(output, observations, standard_frame, select)
        n_parameters = int(np.asarray(output.final_parameters, dtype=float).size)

        row = {
            "strategy": labels.get(key, key),
            "n_sources": int(frame["source_set_id"].nunique()) if not frame.empty else 0,
        }
        if not frame.empty:
            row.update(_sigma_summary(frame, factor))
        row.update(
            _scores(
                frame,
                chi2_per_set,
                lags,
                n_parameters=n_parameters,
                whitened=whitened_residuals_for(
                    output, observations, standard_frame, frame.index, select=select
                ),
            )
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=list(OVERVIEW_COLUMNS))


def _weighted_frame(
    output: est_an.EstimationOutput,
    observations: obs.ObservationCollection,
    standard_frame: pd.DataFrame,
    select: str | None,
) -> pd.DataFrame:
    """Return the accepted rows that carry an assigned weight.

    The residuals are written back onto the collection first, because the
    collection the estimation stage saved carries the *pre-fit* ones: the
    estimator's own are only in the output.
    """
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
    return frame.loc[finite]


def _sigma_summary(group: pd.DataFrame, factor: float) -> dict:
    """Return the count and the sigma range of one group."""
    first = group["sigma_first_rad"].to_numpy("float64") * factor
    second = group["sigma_second_rad"].to_numpy("float64") * factor
    return {
        "n_observations": int(len(group)),
        "n_weights": int(len(group[["weight_first", "weight_second"]].drop_duplicates())),
        "sigma_first_min": float(np.min(first)),
        "sigma_first_median": float(np.median(first)),
        "sigma_first_max": float(np.max(first)),
        "sigma_second_min": float(np.min(second)),
        "sigma_second_median": float(np.median(second)),
        "sigma_second_max": float(np.max(second)),
    }


def _scores(
    group: pd.DataFrame,
    chi2_per_set: Mapping[int, float],
    lags: int,
    n_parameters: int = 0,
    whitened: np.ndarray | None = None,
) -> dict:
    """Return the reduced chi-squared and the Ljung-Box statistic of one group.

    ``n_parameters`` is subtracted from the degrees of freedom only where the
    group is the whole fit: a fitted parameter is constrained by every
    observation, so it cannot be attributed to one source.

    ``whitened`` is the group's whitened residual series, from
    :func:`~orbitdet.analysis.weight_calibration.whitened_residuals_for`.  The
    Ljung-Box statistic is computed on it rather than on ``r / sigma``: whitening
    is the general normalization and the marginal one is its diagonal special
    case, so a scheme whose weight matrix is correlated within a pass would
    otherwise have its own correlation structure measured as autocorrelation.
    """
    chi_squared = 0.0
    for set_index in group["set_index"].unique():
        value = chi2_per_set.get(int(set_index))
        if value is None:
            logger.warning(
                "Set %s has no chi-squared; it contributes nothing to the group's value.",
                set_index,
            )
            continue
        chi_squared += value

    dof = 2 * len(group) - n_parameters
    q = float("nan")
    if whitened is not None:
        q, _ = ljung_box(whitened, lags)
    return {
        "reduced_chi2": chi_squared / dof if dof > 0 else float("nan"),
        "ljung_box": q,
    }


def _unit_factor(to_unit: str) -> float:
    """Return the factor that converts radians into *to_unit*."""
    try:
        return _UNIT_FACTOR[to_unit]
    except KeyError:
        raise ValueError(
            f"Unknown unit '{to_unit}'; expected one of {sorted(_UNIT_FACTOR)}."
        ) from None
