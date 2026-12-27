"""Per-set outlier-rejection summary table.

One row per observation set, with how many observations it held, how many
survived outlier rejection and how many were removed.  This is the tabular
counterpart of the outlier-rejection figure: the figure shows *where* the
rejected observations sit, the table says *how many* each set lost.

Where the counts come from
--------------------------
A collection saved after outlier rejection no longer holds the rejected
observations, so it cannot say how many were removed.  The table therefore reads
a complementary pair:

``observations``
    The collection *with* its pre-fit residuals, before rejection.  Every row is
    present, so it supplies the total.
``filtered_observations``
    The post-rejection collection.  Diffing the two marks the rejected rows.

Either stage that records a rejection can supply the pair: the estimation stage
saves both, and so does the standalone outlier-rejection component.

:meth:`~orbitdet.analysis.access.ObservationAccess.mark_rejected_against` does
the diff, so the counts here are the same ones the figure draws.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import pandas as pd

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.tables.base import Table, source_label

logger = logging.getLogger(__name__)

__all__ = ["OutlierRejectionTable"]

#: Default grouping: one row per observation set.
#:
#: ``set_id`` alone is the observatory code, so several datasets from one station
#: would collapse into a single row.  The outlier engine keys its own per-set
#: report on ``{source_set_id}_{observatory_code}``, so the table groups on the
#: same pair to give one row per set.
_DEFAULT_BY: tuple[str, ...] = ("source_set_id", "observatory_code")

#: Columns the table always derives, in output order.
COLUMNS: tuple[str, ...] = (
    "n_total",
    "n_accepted",
    "n_rejected",
    "rejected_percent",
)


class OutlierRejectionTable(Table):
    """Count the observations each set lost to outlier rejection.

    Parameters
    ----------
    access : ObservationAccess
        The access layer built from the collection saved *with* its pre-fit
        residuals, i.e. before rejection.  Every row must still be present, or
        the totals will be short.
    filtered : ObservationAccess
        The access layer built from the post-rejection collection.  The rows it
        no longer holds are the rejected ones.
    by : Sequence[str]
        Grouping columns, as any column the derived frame carries.  Defaults to
        ``("set_id",)``; ``("observatory_code",)`` or
        ``("data_source", "observatory_code")`` are equally valid.
    columns : Sequence[str], optional
        Extra frame columns to carry through, read per group.  They should be
        constant within a group.
    only_rejected : bool
        Keep only the groups that lost at least one observation.  Defaults to
        ``True``: a table of the rejection is about the sets that were affected,
        and the 20-odd sets that lost nothing would otherwise bury them.  Set
        ``False`` to list every set.
    source_labels : Mapping[str, str], optional
        Displayed source name per ``source_set_id``.  When given, the table
        carries a ``source`` column and sorts by it, so the rows read in
        publication order rather than by set identifier.  The shared
        ``conf/tables/_source_labels.yaml`` supplies this.
    name : str, optional
        Base name for the published files.  Defaults to ``outlier_rejection``.

    Raises
    ------
    ValueError
        If a grouping column is absent from the frame.
    """

    def __init__(
        self,
        access: ObservationAccess,
        filtered: ObservationAccess,
        by: Sequence[str] = _DEFAULT_BY,
        columns: Sequence[str] | None = None,
        only_rejected: bool = True,
        source_labels: Mapping[str, str] | None = None,
        name: str | None = None,
    ):
        super().__init__(name or "outlier_rejection")
        self.access = access
        self.filtered = filtered
        self.by = tuple(by)
        self.source_labels = dict(source_labels or {})
        self.columns = tuple(columns or ())
        self.only_rejected = bool(only_rejected)

    def _build(self) -> pd.DataFrame:
        """Build the summary table, one row per group."""
        # Mark the rejected rows on the pre-rejection frame.  This is the same
        # diff the figure uses, so the two cannot disagree.
        self.access.mark_rejected_against(self.filtered)
        frame = self.access.frame

        if frame.empty:
            return pd.DataFrame()

        missing = [column for column in self.by if column not in frame.columns]
        if missing:
            raise ValueError(
                f"OutlierRejectionTable: grouping column(s) {missing} are not in "
                f"the frame. Available: {sorted(frame.columns)}."
            )

        rejected = frame["rejected"].astype(bool)
        keys = list(self.by)
        records: list[dict] = []

        for key, group in frame.groupby(keys, dropna=False, sort=True):
            key_values = key if isinstance(key, tuple) else (key,)
            record: dict = dict(zip(keys, key_values, strict=True))

            # A single readable label for the set, matching the outlier engine's
            # own ``{source_set_id}_{observatory_code}`` key.  Only added when
            # the grouping is the default pair, so a custom grouping is not
            # given a column it did not ask for.
            if keys == list(_DEFAULT_BY):
                record["set"] = "_".join(str(value) for value in key_values)
                # The displayed source name, so the rows read in publication
                # order rather than by set identifier.
                record["source"] = source_label(
                    str(key_values[0]), group, self.source_labels
                )

            group_rejected = rejected.loc[group.index]
            n_total = int(len(group))
            n_rejected = int(group_rejected.sum())
            record["n_total"] = n_total
            record["n_accepted"] = n_total - n_rejected
            record["n_rejected"] = n_rejected
            record["rejected_percent"] = 100.0 * n_rejected / n_total if n_total else float("nan")

            for column in self.columns:
                if column not in group.columns:
                    logger.warning(
                        "OutlierRejectionTable: extra column '%s' is not in the frame; skipping.",
                        column,
                    )
                    continue
                values = group[column].dropna().unique()
                record[column] = values[0] if len(values) == 1 else ", ".join(map(str, values))

            records.append(record)

        result = pd.DataFrame(records)

        # Keep only the sets that actually lost observations.  The filter runs
        # before the totals row so the totals describe the rows shown, not the
        # whole collection.
        if self.only_rejected and not result.empty:
            result = result.loc[result["n_rejected"] > 0].reset_index(drop=True)

        # Sort by the displayed source name, so the rows read in publication
        # order rather than by set identifier.  The set id is the tie-breaker, so
        # two datasets from one source keep a stable order.
        if "source" in result.columns and not result.empty:
            result = result.sort_values(["source", "set"], kind="stable").reset_index(drop=True)

        # A totals row makes the table readable without the reader adding up a
        # column of counts.  It is appended rather than computed by the writer so
        # the CSV and the LaTeX agree.
        if not result.empty:
            total = {column: "" for column in result.columns}
            # The label goes in the first column the table actually shows, so a
            # config that selects ``source`` before ``set`` still reads
            # "Total" in the leftmost cell.
            if "source" in total:
                total["source"] = "Total"
            elif "set" in total:
                total["set"] = "Total"
            else:
                total[keys[0]] = "Total"
            total["n_total"] = int(result["n_total"].sum())
            total["n_accepted"] = int(result["n_accepted"].sum())
            total["n_rejected"] = int(result["n_rejected"].sum())
            n_total = total["n_total"]
            total["rejected_percent"] = (
                100.0 * total["n_rejected"] / n_total if n_total else float("nan")
            )
            result = pd.concat([result, pd.DataFrame([total])], ignore_index=True)

        return result
