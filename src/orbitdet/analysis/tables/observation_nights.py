"""Observation-night counts per dataset, one row per group.

An observing night is not a calendar day: it is a run of observations separated
by less than a gap, which is the same rule the weighting subsystem partitions on
and the post-fit table counts its independent measurements with.  This table
reports that count per dataset, so the reader can see how many independent
nights a dataset's observation count actually rests on - 874 observations spread
over 872 nights and 874 observations spread over 15 nights are very different
datasets, and the observation count alone does not say which is which.

The clustering is :func:`orbitdet.analysis.clustering.cluster_by_gap`, applied
per observation set.  Two sets are separate observation series, so their epochs
must not be merged into one night series; a group that spans several sets - which
is what grouping by observatory does - therefore reports the sum of the per-set
counts rather than a re-clustering of the pooled epochs.

The default gap is the ground-based weighting config's ``gap_threshold_hours``,
so the nights here are the timeframes the weighting assigned one sigma per.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import pandas as pd

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.frames import analysis_frame
from orbitdet.analysis.tables.base import Table, source_label
from orbitdet.analysis.tables.postfit_residual_summary import (
    DEFAULT_CLUSTER_GAP_HOURS,
    _n_clusters,
)

logger = logging.getLogger(__name__)

__all__ = ["ObservationNightCountTable", "COLUMNS", "DEFAULT_GROUP_BY"]

#: Columns the table derives, in output order.
COLUMNS: tuple[str, ...] = (
    "source",
    "observatory_code",
    "n_observations",
    "n_nights",
    "observations_per_night",
)

#: Default grouping column: one row per academic source.
DEFAULT_GROUP_BY = "source_set_id"


def _observatory_codes(group: pd.DataFrame) -> str:
    """Return the observatory codes a group's observations came from."""
    if "observatory_code" not in group.columns:
        return ""
    codes = group["observatory_code"].dropna().astype(str).unique()
    return ", ".join(sorted(codes))


class ObservationNightCountTable(Table):
    """Count the observation nights each dataset spans.

    Parameters
    ----------
    access : ObservationAccess
        The access layer whose derived frame is counted.  When it was marked
        against the post-rejection collection, ``include_rejected: false`` drops
        the rows the fit discarded, so the counts describe the fit's input set.
    by : str
        Grouping column: ``"source_set_id"`` (default) gives one row per
        academic source, ``"observatory_code"`` one row per observing station.
    gap_hours : float
        Epoch gap above which a new night starts.  Defaults to
        :data:`~orbitdet.analysis.tables.postfit_residual_summary.DEFAULT_CLUSTER_GAP_HOURS`,
        the ground-based weighting config's ``gap_threshold_hours``.
    cluster_gaps : Mapping[str, float | None], optional
        Per-source overrides of ``gap_hours``, keyed by ``source_set_id``.  A
        ``"default"`` entry applies to every source without its own, and
        ``None`` disables clustering for a source, so every observation counts
        as its own night.
    include_rejected : bool
        Whether rows removed by outlier rejection contribute.  Defaults to
        ``False``: the counts describe the fit's input set.
    source_labels : Mapping[str, str], optional
        Overrides for the displayed source name, keyed by ``source_set_id``.
    observatory_labels : Mapping[str, str], optional
        Overrides for the displayed observatory name, keyed by
        ``observatory_code``.  Used when ``by="observatory_code"``.
    name : str, optional
        Base name for the published files.  Defaults to ``observation_nights``.
    writers : Mapping[str, LatexTableWriter], optional
        LaTeX renderers keyed by style name.

    Raises
    ------
    ValueError
        If ``by`` is not a column of the frame, or the rejected rows cannot be
        identified while ``include_rejected`` is false.
    """

    def __init__(
        self,
        access: ObservationAccess,
        by: str = DEFAULT_GROUP_BY,
        gap_hours: float = DEFAULT_CLUSTER_GAP_HOURS,
        cluster_gaps: Mapping[str, float | None] | None = None,
        include_rejected: bool = False,
        source_labels: Mapping[str, str] | None = None,
        observatory_labels: Mapping[str, str] | None = None,
        name: str | None = None,
        writers=None,
    ):
        super().__init__(name or "observation_nights", writers=writers)
        self.access = access
        self.by = str(by)
        self.gap_hours = float(gap_hours)
        self.cluster_gaps = dict(cluster_gaps or {})
        self.include_rejected = bool(include_rejected)
        self.source_labels = dict(source_labels or {})
        self.observatory_labels = dict(observatory_labels or {})

    def _build(self) -> pd.DataFrame:
        """Build the table, one row per group plus a total."""
        frame = analysis_frame(self.access, unit=None, scan=False, normalized=False)

        if not self.include_rejected:
            if "rejected" not in frame.columns:
                raise ValueError(
                    "ObservationNightCountTable: the collection carries no "
                    "'rejected' column, so the fit's input set cannot be "
                    "identified.  Mark the access layer against the "
                    "post-rejection collection, or set include_rejected: true."
                )
            frame = frame.loc[~frame["rejected"].astype(bool)]
        if frame.empty:
            return pd.DataFrame(columns=list(COLUMNS))

        if self.by not in frame.columns:
            raise ValueError(
                f"ObservationNightCountTable: grouping column '{self.by}' is not in "
                f"the frame. Available: {sorted(frame.columns)}."
            )

        records = [
            self._row(str(group_id), group)
            for group_id, group in frame.groupby(self.by, dropna=False, sort=True)
        ]
        result = pd.DataFrame(records, columns=list(COLUMNS))
        result = result.sort_values("source", kind="stable").reset_index(drop=True)
        return pd.concat([result, self._total(frame)], ignore_index=True)

    def _gap_hours(self, source_id: str) -> float | None:
        """Return the night gap (hours) that applies to one source."""
        if source_id in self.cluster_gaps:
            gap = self.cluster_gaps[source_id]
        elif "default" in self.cluster_gaps:
            gap = self.cluster_gaps["default"]
        else:
            gap = self.gap_hours
        return None if gap is None else float(gap)

    def _n_nights(self, group: pd.DataFrame) -> int:
        """Return the number of nights a group spans, summed over its sets.

        Clustering is done per set, because two sets are separate observation
        series and their epochs must not be merged into one night series.  The
        gap is looked up per set from its ``source_set_id``, so an observatory
        group that spans several sources keeps each set's own gap.
        """
        n_nights = 0
        for _, rows in group.groupby("set_index", sort=True):
            source_id = ""
            if "source_set_id" in rows.columns:
                source_ids = rows["source_set_id"].dropna().unique()
                if len(source_ids) > 1:
                    logger.warning(
                        "ObservationNightCountTable: a set spans several sources %s; "
                        "using the first source's night gap.",
                        sorted(str(value) for value in source_ids),
                    )
                source_id = str(source_ids[0]) if len(source_ids) else ""
            gap_hours = self._gap_hours(source_id)
            if gap_hours is None:
                n_nights += len(rows)
                continue
            n_nights += _n_clusters(rows["epoch_tdb"].to_numpy("float64"), gap_hours * 3600.0)
        return n_nights

    def _row(self, group_id: str, group: pd.DataFrame) -> dict:
        """Return one group's row of the table."""
        n_observations = int(len(group))
        n_nights = self._n_nights(group)
        return {
            "source": self._group_name(group_id, group),
            "observatory_code": _observatory_codes(group),
            "n_observations": n_observations,
            "n_nights": int(n_nights),
            "observations_per_night": (n_observations / n_nights if n_nights else float("nan")),
        }

    def _total(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the totals row, pooled over every group."""
        n_observations = int(len(frame))
        n_nights = self._n_nights(frame)
        total = {
            "source": "Total",
            # Left blank, as the other summaries leave their grouping cell: the
            # total is every station by definition.
            "observatory_code": "",
            "n_observations": n_observations,
            "n_nights": int(n_nights),
            "observations_per_night": (n_observations / n_nights if n_nights else float("nan")),
        }
        return pd.DataFrame([total], columns=list(COLUMNS))

    def _group_name(self, group_id: str, group: pd.DataFrame) -> str:
        """Resolve the displayed label for one group."""
        if self.by == "source_set_id":
            return source_label(group_id, group, self.source_labels)
        if self.by == "observatory_code":
            return str(self.observatory_labels.get(group_id, group_id))
        return group_id
