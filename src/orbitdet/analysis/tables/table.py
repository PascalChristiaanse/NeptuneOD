"""The table model: a frame, a list of columns, and a row system.

A table is a :class:`Frame` (a dataframe plus the artifacts its columns may
need), a list of :class:`~orbitdet.analysis.tables.columns.Column` objects, and
a ``group_by`` that decides what one row is.  :meth:`Table.build` groups the
frame, asks each column for one cell per group, optionally filters and sorts the
rows, and appends a total row computed over the pooled groups.

``group_by=None`` means each frame row is one table row, which is what a
pre-aggregated table (one row per parameter, per fit, per paper) uses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:  # pragma: no cover - import for annotations only
    from orbitdet.analysis.tables.columns import Column

__all__ = ["Frame", "Group", "Table", "TableContext"]


def _frame_columns(data: pd.DataFrame) -> list[Column]:
    """Return one :class:`FrameColumn` per column of *data*, in its own order."""
    from orbitdet.analysis.tables.columns import FrameColumn

    return [FrameColumn(str(name)) for name in data.columns]


def _as_list(value: str | Sequence[str] | None) -> list[str] | None:
    """Normalise a config value to a plain list of column names.

    A Hydra config hands over a ``ListConfig`` rather than a list, and pandas
    treats anything that is not a list as a single key, so the conversion has to
    happen before the value reaches it.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


@dataclass
class TableContext:
    """Artifacts a column may need beyond the frame itself.

    Every field is optional: a column that needs one raises a clear error when
    it is missing, so a table config that asks for a statistic its source does
    not supply fails loudly rather than publishing a column of blanks.
    """

    access: Any = None
    output: Any = None
    observations: Any = None
    standard_frame: pd.DataFrame | None = None
    chi2_per_set: dict[int, float] | None = None
    n_parameters: int = 0
    select: str | None = None


@dataclass
class Frame:
    """The rows a table is built from, plus the context its columns read."""

    data: pd.DataFrame
    context: TableContext = field(default_factory=TableContext)


@dataclass
class Group:
    """One row's worth of input: the group's rows and the values computed so far.

    ``values`` is filled in column order, so a column that derives from an
    earlier one (a ratio of two counts, a reduced chi-squared) reads it from
    here.  ``is_total`` marks the pooled group the total row is computed from.
    """

    key: object
    rows: pd.DataFrame
    frame: pd.DataFrame
    context: TableContext
    values: dict[str, object] = field(default_factory=dict)
    is_total: bool = False


class Table:
    """A frame reduced to one row per group by a list of columns.

    Parameters
    ----------
    frame : Frame
        The rows and the context the columns read.
    columns : Sequence[Column] | None
        The columns to compute, in output order.  ``None`` shows every column of
        the frame in its own order, which is what a pre-aggregated source whose
        columns depend on the data - a sweep's truth table, whose toggles differ
        per group - needs.
    group_by : str | Sequence[str] | None
        The row system: the column(s) to group by.  ``None`` makes each frame
        row one table row.
    total : bool
        Whether to append a total row computed over the pooled groups.
    sort_by : str | Sequence[str] | None
        Column(s) to sort the rows by, after filtering and before the total.
    filter : str | None
        A pandas query applied to the built rows, e.g. ``"n_rejected > 0"``.
        The total row describes the rows that survive the filter.
    """

    def __init__(
        self,
        frame: Frame,
        columns: Sequence[Column] | None = None,
        group_by: str | Sequence[str] | None = None,
        total: bool = False,
        sort_by: str | Sequence[str] | None = None,
        filter: str | None = None,
    ):
        self.frame = frame
        self.columns = list(columns) if columns is not None else _frame_columns(frame.data)
        self.group_by = _as_list(group_by)
        self.total = bool(total)
        self.sort_by = _as_list(sort_by)
        self.filter = filter

    def build(self) -> pd.DataFrame:
        """Compute the table and return it as a dataframe."""
        data = self.frame.data
        rows = []
        for group in self._groups(data):
            group.values = {}
            for column in self.columns:
                group.values[column.name] = column.compute(group)
            rows.append((group, group.values))

        result = pd.DataFrame(
            [values for _, values in rows],
            columns=[column.name for column in self.columns],
        )

        if self.filter and not result.empty:
            kept = result.query(self.filter)
            indices = list(kept.index)
            result = kept.reset_index(drop=True)
            rows = [rows[index] for index in indices]

        if self.sort_by and not result.empty:
            order = result.sort_values(self.sort_by, kind="stable").index
            result = result.loc[order].reset_index(drop=True)
            rows = [rows[index] for index in order]

        if self.total:
            pooled = self._pooled(rows, data)
            pooled.values = {}
            totals: dict[str, object] = {}
            for column in self.columns:
                value = column.total(pooled, totals)
                pooled.values[column.name] = value
                totals[column.name] = value
            result = pd.concat(
                [result, pd.DataFrame([pooled.values], columns=list(result.columns))],
                ignore_index=True,
            )

        # A hidden column is computed but not shown: it exists so a later column
        # can derive from it (a reduced chi-squared divides by a count the table
        # does not print).  Dropping it last keeps it available to ``filter`` and
        # ``sort_by``.
        hidden = [column.name for column in self.columns if column.hidden]
        return result.drop(columns=hidden) if hidden else result

    def _groups(self, data: pd.DataFrame) -> list[Group]:
        """Split the frame into the groups one table row is computed from."""
        if self.group_by is None:
            return [
                Group(
                    key=index,
                    rows=data.iloc[[position]],
                    frame=data,
                    context=self.frame.context,
                )
                for position, index in enumerate(data.index)
            ]

        keys = self.group_by
        missing = [key for key in keys if key not in data.columns]
        if missing:
            raise ValueError(
                f"Table: grouping column(s) {missing} are not in the frame. "
                f"Available: {sorted(data.columns)}."
            )
        return [
            Group(key=key, rows=rows, frame=data, context=self.frame.context)
            for key, rows in data.groupby(keys, dropna=False, sort=True)
        ]

    def _pooled(self, rows: list[tuple[Group, dict]], data: pd.DataFrame) -> Group:
        """Return the group the total row is computed from."""
        if rows:
            pooled_rows = pd.concat([group.rows for group, _ in rows])
        else:
            pooled_rows = data.iloc[0:0]
        return Group(
            key=None,
            rows=pooled_rows,
            frame=data,
            context=self.frame.context,
            is_total=True,
        )
