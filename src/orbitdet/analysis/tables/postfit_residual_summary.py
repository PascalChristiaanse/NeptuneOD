"""Post-fit residual statistics per source or per observatory code.

The pre-fit summary (:mod:`orbitdet.analysis.tables.prefit_residual_summary`)
says how far NEP097 sits from the observations.  This table says how well the
*fitted* trajectory explains them, and it reports the four statistics that
together decide whether the fit's residuals are the noise the weights claim:

``rms``
    The pooled residual RMS over both components, in arcseconds.  It is the
    scale of the misfit and the only column here that does not depend on the
    weights at all.
``reduced_chi2``
    ``chi2 / nu`` with ``chi2 = r^T W r`` the exact quadratic form over the
    group's sets, so a block-diagonal weight matrix contributes its
    correlations.  ``nu`` counts the *independent* measurements, not the
    observations - see below.
``mean_residual``
    The mean normalized residual per component, ``mean(r / sigma)``.  A
    weighting scheme cannot remove a systematic offset, so a non-zero mean says
    the misfit is structured rather than random.
``ljung_box``
    The Ljung-Box ``Q`` statistic on the *whitened* residuals ``L^T r`` in epoch
    order.  It tests whether the residuals are white: a scheme that inflates
    sigmas to absorb correlated error passes the chi-squared test and fails this
    one.  Whitening is the general normalization and dividing by the marginal
    sigma is its diagonal special case, so the statistic stays valid for a
    scheme whose weight matrix is correlated within a pass - the Gaia transit
    covariance, the Voyager 2 component scheme.

Grouping
--------
By default the table groups by ``source_set_id``, giving one row per academic
source.  Setting ``by="observatory_code"`` groups by the observing station
instead, so a station that published several datasets contributes one row.  The
statistics are pooled over the group's sets in both cases; the cluster gap is
still looked up per set from its ``source_set_id``, so an observatory group that
spans several sources keeps each set's own gap.

The ``observatory_code`` column reports which station(s) a row's observations
came from, whatever the grouping is.  A source-grouped row is normally one
station, but a paper that reports from two sites gives a comma-separated list
rather than being split into two rows, which would break the one-row-per-source
reading.  The ``Total`` row leaves the cell blank: it is every station by
definition, and listing them all would overflow the column.

How time clustering is handled
------------------------------
The pipeline's :func:`~orbitdet.analysis.weight_calibration.chi2_and_dof`
counts ``nu = 2 N - p``, i.e. it treats every observation as an independent
measurement.  For this fit that is wrong for the ground-based sources, and wrong
in a way that is visible: the ground-based weighting scheme
(``hybrid_geometric_v2``) assigns one sigma per *timeframe* - a night, or a run
of observations separated by less than the configured gap.  Every observation in
a timeframe therefore shares a single scale error, so the timeframe, not the
observation, is the independent unit.  Counting observations inflates ``nu`` by
roughly the mean number of observations per night and drives ``chi2 / nu`` to
~0.02-0.12, which reads as a fit that is "too good" when it is really a fit whose
residuals are correlated within a night.

The rule this table applies is per set, and it follows what the weight matrix
actually models:

* A set with a **full (block-diagonal) weight matrix** already carries the
  intra-transit correlation in ``W``, so ``chi2 = r^T W r`` is distributed as
  ``chi2(2N)`` and the nominal ``2 N`` is the right count.  This is Gaia: its
  weights are block-diagonal within a transit, so its clustering is *already*
  handled and the two chi-squared columns agree.
* A set with **diagonal weights** does not model the correlation, so
  ``E[chi2] = tr(W C) < 2 N`` and the independent count is the number of time
  clusters.  This is every ground-based source.

The ``N_ind`` column is that count, so ``chi2 / nu`` is verifiable from the table
itself: ``chi2 / nu = chi2 / (2 N_ind)`` for a source row.  The nominal
``2 N`` value is reported beside it, so the effect of the clustering is visible
rather than asserted.  For the ground-based sources the clustered value lands
near 1, which is what a calibrated weighting scheme should produce; the nominal
value does not.

Voyager 2 is the exception that proves the rule.  Its ``layered`` strategy
assigns *fixed* a-priori sigmas (1" pre-encounter, 4" post-encounter) rather than
a scale estimated from the data, so there is no data-driven correlation for a
cluster count to correct and the 8 h ground-based gap has no physical meaning for
a flyby.  Its ``cluster_gaps`` entry is therefore ``null``: every observation
counts, and its ``chi2 / nu`` measures whether the fixed sigmas are the right
size rather than whether the residuals are white.

The cluster gap is per source, because the sources cluster on different scales.
The default reproduces the clustering the weighting actually applied: the 8 h
ground-based gap yields exactly the timeframe count in the fit's
``observation_weights.csv``.

Degrees of freedom and the fitted parameters
--------------------------------------------
The ten fitted parameters are constrained by the whole fit, not by any one
source, so they are subtracted only from the ``Total`` row.  A per-source row
reports ``chi2 / nu`` with ``nu`` the source's own independent measurements;
subtracting all ten from a source with five observations would make its reduced
chi-squared undefined for no good reason.

The ``Total`` row's Ljung-Box score is left undefined: pooling three instruments
into one epoch-ordered series is not a white-noise test of anything.

Source names
------------
The frame's ``reference`` column carries the full bibliographic record, whose
first line is the author-year citation.  That first line is the default label; a
config can override any source with ``source_labels``, which is how a long author
list becomes ``"Veiga et al. (1996)"``.  The shared
``conf/tables/_source_labels.yaml`` supplies the same mapping the pre-fit and
outlier-rejection tables use, so the three cannot drift apart.

When grouping by ``observatory_code``, the displayed label is the observatory
code itself unless ``observatory_labels`` overrides it.  The shared
``conf/tables/_observatory_labels.yaml`` supplies the names the
observatory-grouped table prints, so a row can be matched against the residual
figures, which name the same stations from the MPC catalogue.

Example
-------
::

    from orbitdet.analysis.tables import PostfitResidualSummaryTable

    table = PostfitResidualSummaryTable(
        output,
        observations=filtered_collection,
        standard_frame=frame,
        source_labels={"nm0003": "Veiga et al. (1996)"},
    )
    frame = table._build()
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.clustering import cluster_by_gap
from orbitdet.analysis.frames import analysis_frame
from orbitdet.analysis.statistics import DEFAULT_LJUNG_BOX_LAGS, ljung_box
from orbitdet.analysis.tables.base import Table, source_label
from orbitdet.analysis.weight_calibration import chi2_by_set, whitened_residuals_for

if TYPE_CHECKING:  # pragma: no cover - import for annotations only
    from tudatpy.estimation import estimation_analysis as est_an
    from tudatpy.estimation import observations as obs

logger = logging.getLogger(__name__)

__all__ = [
    "PostfitResidualSummaryTable",
    "COLUMNS",
    "DEFAULT_CLUSTER_GAP_HOURS",
    "DEFAULT_GROUP_BY",
]

#: Columns the table derives, in output order.
COLUMNS: tuple[str, ...] = (
    "source",
    "observatory_code",
    "n_observations",
    "n_independent",
    "rms",
    "reduced_chi2",
    "reduced_chi2_nominal",
    "mean_residual_first",
    "mean_residual_second",
    "ljung_box",
)

#: Default grouping column: one row per academic source.
DEFAULT_GROUP_BY = "source_set_id"

#: Default epoch gap (hours) above which a new independent cluster starts.
#:
#: Eight hours is the ground-based weighting config's ``gap_threshold_hours``,
#: so the clusters here are the timeframes the weighting assigned one sigma per.
DEFAULT_CLUSTER_GAP_HOURS = 8.0

#: Per-source overrides of :data:`DEFAULT_CLUSTER_GAP_HOURS`, keyed by
#: ``source_set_id``.  ``None`` disables clustering for that source, so every
#: observation counts as independent.
DEFAULT_CLUSTER_GAPS: dict[str, float | None] = {
    # Gaia's weights are block-diagonal within a transit, so its sets take the
    # ``2 N`` branch and this gap is unused.  It is kept so a diagonal-weight
    # Gaia variant clusters on the transit scale rather than on a night.
    "gaia_triton": 0.5,
    # Voyager 2's sigmas are fixed a-priori constants, not a scale estimated
    # from the data, so there is no data-driven correlation to correct for.
    "voyager_triton": None,
}

#: Reporting units and the factor that converts radians into them.
_UNIT_FACTOR: dict[str, float] = {
    "rad": 1.0,
    "arcsec": float(np.rad2deg(1.0) * 3600.0),
    "mas": float(np.rad2deg(1.0) * 3600.0) * 1e3,
}


def _n_clusters(epochs: np.ndarray, gap_seconds: float) -> int:
    """Return the number of gap-separated clusters in *epochs*.

    Parameters
    ----------
    epochs : np.ndarray
        Observation epochs, in any order.  Non-finite entries are dropped.
    gap_seconds : float
        Epoch gap above which a new cluster starts.

    Returns
    -------
    int
        The cluster count, ``0`` when there are no finite epochs.
    """
    epochs = np.asarray(epochs, dtype="float64").ravel()
    epochs = epochs[np.isfinite(epochs)]
    if epochs.size == 0:
        return 0
    return int(cluster_by_gap(epochs, gap_seconds).max()) + 1


def _rms(values: np.ndarray) -> float:
    """Root-mean-square of the finite entries, NaN when there are none."""
    values = np.asarray(values, dtype="float64").ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(values**2)))


def _mean(values: np.ndarray) -> float:
    """Mean of the finite entries, NaN when there are none."""
    values = np.asarray(values, dtype="float64").ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(np.mean(values))


def _observatory_codes(group: pd.DataFrame) -> str:
    """Return the observatory codes a group's observations came from.

    A group is normally one station, so the cell is that station's code.  A
    source-grouped row can span several stations - one paper reporting from two
    sites - so the codes are joined in sorted order rather than the row being
    split, which would break the one-row-per-source reading.  An empty group, or
    a frame without the column, gives an empty cell.
    """
    if "observatory_code" not in group.columns:
        return ""
    codes = group["observatory_code"].dropna().astype(str).unique()
    return ", ".join(sorted(codes))


class PostfitResidualSummaryTable(Table):
    """Summarise the post-fit residuals of several sources in one table.

    Parameters
    ----------
    output : est_an.EstimationOutput
        The fit whose residuals are scored.  Its ``final_residuals`` are written
        back onto *observations* so the access layer can pair each residual with
        the weight the fit applied to it, and its ``final_parameters`` supply the
        parameter count ``p`` the ``Total`` row's degrees of freedom subtract.
    observations : obs.ObservationCollection
        The *filtered* collection the fit was run against - the one the
        estimation stage saved after outlier rejection.  Its sets carry the
        applied weights, and its observation order is the order
        ``final_residuals`` is laid out in.
    standard_frame : pd.DataFrame
        The standard frame the collection was built from.  Supplies the
        provenance columns (``source_set_id``, ``observatory_code``,
        ``reference``, ``epoch_tdb``).
    by : str
        Grouping column: ``"source_set_id"`` (default) gives one row per
        academic source, ``"observatory_code"`` one row per observing station.
    source_labels : Mapping[str, str], optional
        Overrides for the displayed source name, keyed by ``source_set_id``.  Use
        this to shorten a long author list.
    observatory_labels : Mapping[str, str], optional
        Overrides for the displayed observatory name, keyed by
        ``observatory_code``.  Used when ``by="observatory_code"``.
    cluster_gaps : Mapping[str, float | None], optional
        Epoch gap in hours above which a new independent cluster starts, keyed by
        ``source_set_id``.  A ``"default"`` entry applies to every source without
        its own, and ``None`` disables clustering for a source.  Defaults to
        :data:`DEFAULT_CLUSTER_GAP_HOURS` with the :data:`DEFAULT_CLUSTER_GAPS`
        overrides.
    lags : int
        Lags the Ljung-Box statistic sums over.
    to_unit : str
        Reporting unit for the RMS column: ``"arcsec"`` (default), ``"mas"`` or
        ``"rad"``.
    name : str, optional
        Base name for the published files.  Defaults to
        ``postfit_residual_summary``.
    writers : Mapping[str, LatexTableWriter], optional
        LaTeX renderers keyed by style name.

    Raises
    ------
    ValueError
        If ``to_unit`` is unknown, or ``by`` is not a column of the frame.
    """

    def __init__(
        self,
        output: est_an.EstimationOutput,
        observations: obs.ObservationCollection,
        standard_frame: pd.DataFrame,
        by: str = DEFAULT_GROUP_BY,
        source_labels: Mapping[str, str] | None = None,
        observatory_labels: Mapping[str, str] | None = None,
        cluster_gaps: Mapping[str, float | None] | None = None,
        lags: int = DEFAULT_LJUNG_BOX_LAGS,
        to_unit: str = "arcsec",
        name: str | None = None,
        writers=None,
    ):
        super().__init__(name or "postfit_residual_summary", writers=writers)
        if to_unit not in _UNIT_FACTOR:
            raise ValueError(f"Unknown unit '{to_unit}'; expected one of {sorted(_UNIT_FACTOR)}.")
        self.output = output
        self.observations = observations
        self.standard_frame = standard_frame
        self.by = str(by)
        self.source_labels = dict(source_labels or {})
        self.observatory_labels = dict(observatory_labels or {})
        self.cluster_gaps = dict(cluster_gaps or {})
        self.lags = int(lags)
        self.to_unit = to_unit

    def _build(self) -> pd.DataFrame:
        """Build the summary table, one row per group plus a total."""
        factor = _UNIT_FACTOR[self.to_unit]
        n_parameters = int(np.asarray(self.output.final_parameters, dtype=float).size)

        # The exact chi-squared per set, so a block-diagonal weight matrix
        # contributes its correlations.  A group is a collection of sets, and its
        # chi-squared is the sum of theirs.
        chi2_per_set, _ = chi2_by_set(self.output, self.observations, self.standard_frame)

        access = ObservationAccess.build(self.observations, self.standard_frame)
        frame = analysis_frame(access, unit=None, scan=False, normalized=True)
        if "rejected" in frame.columns:
            frame = frame.loc[~frame["rejected"].astype(bool)]
        if frame.empty:
            return pd.DataFrame(columns=list(COLUMNS))

        if self.by not in frame.columns:
            raise ValueError(
                f"PostfitResidualSummaryTable: grouping column '{self.by}' is not in "
                f"the frame. Available: {sorted(frame.columns)}."
            )

        # Whitening is the general normalization; dividing by the marginal sigma
        # is its diagonal special case.  A scheme whose weight matrix is
        # correlated within a pass - the Gaia transit covariance, the Voyager 2
        # component scheme - leaves that correlation in ``r / sigma``, so a
        # Ljung-Box statistic built on the marginal series would measure the
        # scheme's correlation structure rather than the fit.
        records: list[dict] = []
        for group_id, group in frame.groupby(self.by, dropna=False, sort=True):
            records.append(self._row(str(group_id), group, access, chi2_per_set, factor))

        result = pd.DataFrame(records, columns=list(COLUMNS))
        # Sorted by the displayed label, so the rows read in publication order
        # rather than by identifier.
        result = result.sort_values("source", kind="stable").reset_index(drop=True)
        return pd.concat(
            [result, self._total(frame, access, chi2_per_set, n_parameters, factor)],
            ignore_index=True,
        )

    def _gap_hours(self, source_id: str) -> float | None:
        """Return the cluster gap (hours) that applies to one source.

        ``None`` means the source is not clustered: every observation counts as
        an independent measurement.
        """
        if source_id in self.cluster_gaps:
            gap = self.cluster_gaps[source_id]
        elif "default" in self.cluster_gaps:
            gap = self.cluster_gaps["default"]
        else:
            gap = DEFAULT_CLUSTER_GAPS.get(source_id, DEFAULT_CLUSTER_GAP_HOURS)
        return None if gap is None else float(gap)

    def _independent_counts(self, group: pd.DataFrame, access: ObservationAccess) -> int:
        """Return the number of independent scalar measurements in one group.

        A set whose weight matrix is full (or block-diagonal) already models the
        correlation between its observations, so it contributes ``2 N``.  A set
        with diagonal weights does not, so it contributes ``2 n_clusters`` - or
        ``2 N`` when the source is not clustered.

        Clustering is done per set, because two sets are separate observation
        series and their epochs must not be merged into one cluster.  The gap is
        looked up per set from its ``source_set_id``, so an observatory group
        that spans several sources keeps each set's own gap.
        """
        n_independent = 0
        for set_index, rows in group.groupby("set_index", sort=True):
            set_index = int(set_index)
            if "source_set_id" in rows.columns:
                source_ids = rows["source_set_id"].dropna().unique()
                if len(source_ids) > 1:
                    logger.warning(
                        "PostfitResidualSummaryTable: set %s spans several sources %s; "
                        "using the first source's cluster gap.",
                        set_index,
                        sorted(str(value) for value in source_ids),
                    )
                source_id = str(source_ids[0]) if len(source_ids) else ""
            else:
                source_id = ""
            gap_hours = self._gap_hours(source_id)
            if access.has_full_weight_matrix(set_index) or gap_hours is None:
                n_independent += 2 * len(rows)
                continue
            clusters = _n_clusters(rows["epoch_tdb"].to_numpy("float64"), gap_hours * 3600.0)
            n_independent += 2 * clusters
        return n_independent

    def _row(
        self,
        group_id: str,
        group: pd.DataFrame,
        access: ObservationAccess,
        chi2_per_set: Mapping[int, float],
        factor: float,
    ) -> dict:
        """Return one group's row of the summary table."""
        n_observations = int(len(group))

        chi_squared = 0.0
        for set_index in group["set_index"].unique():
            value = chi2_per_set.get(int(set_index))
            if value is None:
                logger.warning(
                    "PostfitResidualSummaryTable: set %s of group '%s' has no "
                    "chi-squared; it contributes nothing to the group's value.",
                    set_index,
                    group_id,
                )
                continue
            chi_squared += value

        n_independent = self._independent_counts(group, access)

        residuals = np.concatenate(
            [
                group["residual_first_rad"].to_numpy("float64"),
                group["residual_second_rad"].to_numpy("float64"),
            ]
        )
        q, _ = ljung_box(
            whitened_residuals_for(
                self.output, self.observations, self.standard_frame, group.index
            ),
            self.lags,
        )

        return {
            "source": self._group_name(group_id, group),
            "observatory_code": _observatory_codes(group),
            "n_observations": n_observations,
            "n_independent": int(n_independent),
            "rms": _rms(residuals) * factor,
            "reduced_chi2": chi_squared / n_independent if n_independent > 0 else float("nan"),
            "reduced_chi2_nominal": (
                chi_squared / (2 * n_observations) if n_observations > 0 else float("nan")
            ),
            "mean_residual_first": _mean(group["z_first"].to_numpy("float64")),
            "mean_residual_second": _mean(group["z_second"].to_numpy("float64")),
            "ljung_box": q,
        }

    def _total(
        self,
        frame: pd.DataFrame,
        access: ObservationAccess,
        chi2_per_set: Mapping[int, float],
        n_parameters: int,
        factor: float,
    ) -> pd.DataFrame:
        """Return the totals row, pooled over every group."""
        n_observations = int(len(frame))
        chi_squared = float(sum(chi2_per_set.values()))

        # Each set keeps its own cluster gap, so the pooled count is the sum of
        # the per-set counts rather than a re-clustering of the pool.
        n_independent = self._independent_counts(frame, access)

        residuals = np.concatenate(
            [
                frame["residual_first_rad"].to_numpy("float64"),
                frame["residual_second_rad"].to_numpy("float64"),
            ]
        )

        # The fitted parameters are constrained by the whole fit, so they are
        # subtracted here and only here.
        dof = n_independent - n_parameters
        nominal_dof = 2 * n_observations - n_parameters
        total = {
            "source": "Total",
            # Left blank, as the outlier-rejection summary leaves its grouping
            # cell: the total is every station by definition, and listing all ten
            # codes would overflow the column.
            "observatory_code": "",
            "n_observations": n_observations,
            "n_independent": int(n_independent),
            "rms": _rms(residuals) * factor,
            "reduced_chi2": chi_squared / dof if dof > 0 else float("nan"),
            "reduced_chi2_nominal": (
                chi_squared / nominal_dof if nominal_dof > 0 else float("nan")
            ),
            "mean_residual_first": _mean(frame["z_first"].to_numpy("float64")),
            "mean_residual_second": _mean(frame["z_second"].to_numpy("float64")),
            # Pooling three instruments into one epoch-ordered series is not a
            # white-noise test of anything, so the total reports no score.
            "ljung_box": float("nan"),
        }
        return pd.DataFrame([total], columns=list(COLUMNS))

    def _group_name(self, group_id: str, group: pd.DataFrame) -> str:
        """Resolve the displayed label for one group.

        Precedence depends on the grouping column:

        * ``source_set_id``: an explicit ``source_labels`` override, then the
          parsed ``reference_key``, then ``reference_citation``, then the first
          line of the frame's ``reference``, then the identifier.
        * ``observatory_code``: an explicit ``observatory_labels`` override, then
          the code itself.
        * any other column: the identifier.
        """
        if self.by == "source_set_id":
            return source_label(group_id, group, self.source_labels)
        if self.by == "observatory_code":
            return str(self.observatory_labels.get(group_id, group_id))
        return group_id
