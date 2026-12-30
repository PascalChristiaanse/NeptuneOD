"""Column classes: one class per kind of table cell.

A column computes one cell per row group from the group's rows and the table
context, and knows how to aggregate itself for the total row.  A column that
needs a row system it does not have raises :class:`ValueError` naming the
missing piece, so a table config that asks for a statistic its source cannot
supply fails loudly rather than publishing blanks.

Each class carries a default ``header``, ``format`` and ``alignment``; the
table config's ``writer`` block overrides them.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from orbitdet.analysis.clustering import SECONDS_PER_DAY, cluster_by_gap
from orbitdet.analysis.statistics import (
    DEFAULT_LJUNG_BOX_LAGS,
    interleaved_normalized_residuals,
    ljung_box,
)
from orbitdet.analysis.weight_calibration import whitened_residuals_for

if TYPE_CHECKING:  # pragma: no cover - import for annotations only
    from orbitdet.analysis.tables.table import Group

logger = logging.getLogger(__name__)

__all__ = [
    "COLUMN_TYPES",
    "UNIT_FACTOR",
    "Chi2",
    "Column",
    "ComponentLabel",
    "Count",
    "DistinctCount",
    "DistinctJoin",
    "EpochSpan",
    "FrameColumn",
    "IndependentCount",
    "LjungBox",
    "Mean",
    "NightCount",
    "Ratio",
    "ReducedChi2",
    "ResidualRMS",
    "SigmaStat",
    "SourceLabel",
    "component_labels",
    "source_label",
]

#: Reporting units and the factor that converts radians into them.
UNIT_FACTOR: dict[str, float] = {
    "rad": 1.0,
    "arcsec": float(np.rad2deg(1.0) * 3600.0),
    "mas": float(np.rad2deg(1.0) * 3600.0) * 1e3,
}

#: Default epoch gap (hours) above which a new independent cluster starts.
DEFAULT_CLUSTER_GAP_HOURS = 8.0

#: Per-source overrides of :data:`DEFAULT_CLUSTER_GAP_HOURS`, keyed by
#: ``source_set_id``.  ``None`` disables clustering for that source.
DEFAULT_CLUSTER_GAPS: dict[str, float | None] = {
    "gaia_triton": 0.5,
    "voyager_triton": None,
}


def _first_line(text) -> str:
    """Return the first non-empty line of a bibliographic record."""
    if text is None or (isinstance(text, float) and not math.isfinite(text)):
        return ""
    for line in str(text).splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _column_value(rows: pd.DataFrame, column: str) -> str:
    """Return the first non-null value of *column* in *rows*, or ``""``."""
    if column not in rows.columns:
        return ""
    values = rows[column].dropna()
    if values.empty:
        return ""
    return str(values.iloc[0]).strip()


def source_label(
    group_id: str,
    rows: pd.DataFrame,
    overrides: Mapping[str, str] | None = None,
) -> str:
    """Resolve the displayed name of one source group.

    The parsed ``reference_key`` is the authority: it is the APA in-text citation
    of the paper the dataset publishes, derived from the descriptor rather than
    typed by hand.  An explicit ``overrides`` entry wins, which is how a source
    whose descriptor states no author - Gaia, a communication note - is named.
    The remaining fallbacks exist for a frame built before the column was
    written.

    Precedence: ``overrides``, then ``reference_key``, then
    ``reference_citation``, then the first line of ``reference``, then the
    identifier.

    Parameters
    ----------
    group_id : str
        The grouping value, normally a ``source_set_id``.
    rows : pd.DataFrame
        The rows of that group.
    overrides : Mapping[str, str], optional
        Displayed names keyed by ``group_id``.

    Returns
    -------
    str
        The label to show.
    """
    if overrides and group_id in overrides:
        return str(overrides[group_id])
    for column in ("reference_key", "reference_citation"):
        value = _column_value(rows, column)
        if value:
            return value
    value = _first_line(_column_value(rows, "reference"))
    return value or str(group_id)


def _finite(values) -> np.ndarray:
    """Return the finite entries of *values* as a float array."""
    array = np.asarray(values, dtype="float64").ravel()
    return array[np.isfinite(array)]


def _rms(values) -> float:
    """Root-mean-square of the finite entries, NaN when there are none."""
    finite = _finite(values)
    if finite.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(finite**2)))


def _mean(values) -> float:
    """Mean of the finite entries, NaN when there are none."""
    finite = _finite(values)
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def _unit_factor(unit: str | None) -> float:
    """Return the radians-to-unit factor, or ``1.0`` when no unit is given."""
    if unit is None:
        return 1.0
    if unit not in UNIT_FACTOR:
        raise ValueError(f"Unknown unit '{unit}'; expected one of {sorted(UNIT_FACTOR)}.")
    return UNIT_FACTOR[unit]


def _n_clusters(epochs: np.ndarray, gap_seconds: float) -> int:
    """Return the number of gap-separated clusters in *epochs*."""
    epochs = np.asarray(epochs, dtype="float64").ravel()
    epochs = epochs[np.isfinite(epochs)]
    if epochs.size == 0:
        return 0
    return int(cluster_by_gap(epochs, gap_seconds).max()) + 1


def _gap_hours(
    source_id: str,
    cluster_gaps: Mapping[str, float | None],
    default: float,
) -> float | None:
    """Return the cluster gap (hours) that applies to one source."""
    if source_id in cluster_gaps:
        gap = cluster_gaps[source_id]
    elif "default" in cluster_gaps:
        gap = cluster_gaps["default"]
    else:
        gap = default
    return None if gap is None else float(gap)


def _source_id(rows: pd.DataFrame) -> str:
    """Return the ``source_set_id`` of a set's rows, warning when it spans several."""
    if "source_set_id" not in rows.columns:
        return ""
    source_ids = rows["source_set_id"].dropna().unique()
    if len(source_ids) > 1:
        logger.warning(
            "A set spans several sources %s; using the first source's cluster gap.",
            sorted(str(value) for value in source_ids),
        )
    return str(source_ids[0]) if len(source_ids) else ""


class Column(ABC):
    """One column of a table.

    Parameters
    ----------
    name : str
        Column name in the output frame.
    header : str, optional
        Default display header.  The writer block overrides it.
    format : str, optional
        Default cell format.  The writer block overrides it.
    alignment : str, optional
        Default alignment.  The writer block overrides it.
    """

    def __init__(
        self,
        name: str,
        header: str | None = None,
        format: str | None = None,
        alignment: str | None = None,
        hidden: bool = False,
    ):
        self.name = name
        self.header = header
        self.format = format
        self.alignment = alignment
        self.hidden = bool(hidden)

    @abstractmethod
    def compute(self, group: Group) -> object:
        """Return this column's value for one row group."""

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        """Return this column's value for the total row (default: blank)."""
        return ""


class FrameColumn(Column):
    """A column already present in the frame, constant within a group.

    Raises :class:`ValueError` when the column is missing or varies within a
    group: a varying value has no single cell, and joining the values is what
    :class:`DistinctJoin` is for.
    """

    def __init__(self, name: str, column: str | None = None, **kwargs):
        super().__init__(name, **kwargs)
        self.column = column or name

    def compute(self, group: Group) -> object:
        if self.column not in group.rows.columns:
            raise ValueError(
                f"FrameColumn '{self.name}': column '{self.column}' is not in the frame. "
                f"Available: {sorted(group.rows.columns)}."
            )
        values = group.rows[self.column].dropna().unique()
        if len(values) == 0:
            return float("nan")
        if len(values) > 1:
            raise ValueError(
                f"FrameColumn '{self.name}': column '{self.column}' varies within a group "
                f"({len(values)} distinct values). Use DistinctJoin to join them."
            )
        return values[0]


class Count(Column):
    """The number of rows in the group, optionally matching a query."""

    def __init__(self, name: str, where: str | None = None, **kwargs):
        super().__init__(name, **kwargs)
        self.where = where

    def _count(self, rows: pd.DataFrame) -> int:
        if self.where:
            return int(len(rows.query(self.where)))
        return int(len(rows))

    def compute(self, group: Group) -> object:
        return self._count(group.rows)

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return self._count(group.rows)


class DistinctCount(Column):
    """The number of distinct value combinations of one or more columns."""

    def __init__(self, name: str, columns: Sequence[str], **kwargs):
        super().__init__(name, **kwargs)
        self.columns = list(columns)

    def _count(self, rows: pd.DataFrame) -> int:
        missing = [column for column in self.columns if column not in rows.columns]
        if missing:
            raise ValueError(
                f"DistinctCount '{self.name}': column(s) {missing} are not in the frame. "
                f"Available: {sorted(rows.columns)}."
            )
        return int(len(rows[self.columns].drop_duplicates()))

    def compute(self, group: Group) -> object:
        return self._count(group.rows)

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return self._count(group.rows)


class DistinctJoin(Column):
    """The sorted distinct values of a column, joined by a separator."""

    def __init__(self, name: str, column: str, separator: str = ", ", **kwargs):
        super().__init__(name, **kwargs)
        self.column = column
        self.separator = separator

    def compute(self, group: Group) -> object:
        if self.column not in group.rows.columns:
            raise ValueError(
                f"DistinctJoin '{self.name}': column '{self.column}' is not in the frame. "
                f"Available: {sorted(group.rows.columns)}."
            )
        values = group.rows[self.column].dropna().astype(str).unique()
        return self.separator.join(sorted(values))


class Ratio(Column):
    """``scale * numerator / denominator`` from two earlier columns."""

    def __init__(
        self,
        name: str,
        numerator: str,
        denominator: str,
        scale: float = 1.0,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.numerator = numerator
        self.denominator = denominator
        self.scale = float(scale)

    def _ratio(self, numerator: object, denominator: object) -> float:
        if denominator in (0, None) or not np.isfinite(float(denominator)):
            return float("nan")
        return self.scale * float(numerator) / float(denominator)

    def compute(self, group: Group) -> object:
        return self._ratio(group.values[self.numerator], group.values[self.denominator])

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return self._ratio(totals[self.numerator], totals[self.denominator])


class SourceLabel(Column):
    """The displayed name of a source or observatory group.

    A key the labels dict names is displayed as that entry, which is how an
    observatory code becomes ``Flagstaff (689)``.  A key it does not name is a
    ``source_set_id``, and the name comes from the frame's parsed reference
    columns - the APA in-text citation the descriptor states - so a dataset
    added to a collection names itself without the labels file being edited.

    The dict is the table's ``label_block``, so the per-source and
    per-observatory variants of a table share one column list and differ only in
    which block they name.
    """

    def __init__(self, name: str, labels: Mapping[str, str] | None = None, **kwargs):
        super().__init__(name, **kwargs)
        self.labels = dict(labels or {})

    def compute(self, group: Group) -> object:
        key = group.key
        if isinstance(key, tuple):
            key = key[0]
        key = str(key)
        if key in self.labels:
            return str(self.labels[key])
        return source_label(key, group.rows)

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return "Total"


def component_labels(coordinate_kind: str, observation_type: str = "absolute") -> tuple[str, str]:
    """Return the LaTeX labels of the two residual components.

    Two frame columns decide the label.  ``coordinate_kind`` says *what* the two
    numbers are - right ascension and declination, tangent-plane X/Y, or a
    position angle and separation.  ``observation_type`` says *whether* they are
    absolute coordinates or offsets from a reference body: an absolute RA/Dec
    observation is a position, so its residual is ``alpha_obs - alpha_calc`` and
    the label is ``alpha`` / ``delta``, while a relative observation is already
    an offset, so its residual is a difference of differences and the label is
    ``Delta alpha`` / ``Delta delta``.

    The pipeline's residuals are in *raw* ``(alpha, delta)``: the observable is
    built from true right ascension, so the first component is ``d(alpha)``, not
    ``d(alpha) cos(delta)``.  Labelling it ``d(alpha) cos(delta)`` would claim a
    de-projection the numbers do not carry.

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


class ComponentLabel(Column):
    """The LaTeX label of one residual component, from the frame's semantics.

    Raises :class:`ValueError` when a group spans several coordinate kinds or
    observation types: the two components of one row would then be labelled from
    a mixture, and no single label describes the cell.
    """

    def __init__(
        self,
        name: str,
        index: int = 0,
        kind_column: str = "coordinate_kind",
        type_column: str = "observation_type",
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.index = int(index)
        self.kind_column = kind_column
        self.type_column = type_column

    def compute(self, group: Group) -> object:
        kinds = (
            group.rows[self.kind_column].dropna().unique()
            if self.kind_column in group.rows.columns
            else []
        )
        types = (
            group.rows[self.type_column].dropna().unique()
            if self.type_column in group.rows.columns
            else []
        )
        if len(kinds) > 1:
            raise ValueError(
                f"ComponentLabel '{self.name}': the group spans several coordinate "
                f"kinds {sorted(str(k) for k in kinds)}. Group by a column that "
                "separates them."
            )
        if len(types) > 1:
            raise ValueError(
                f"ComponentLabel '{self.name}': the group spans several observation "
                f"types {sorted(str(t) for t in types)}. Group by a column that "
                "separates them."
            )
        labels = component_labels(
            str(kinds[0]) if len(kinds) else "",
            str(types[0]) if len(types) else "absolute",
        )
        return labels[self.index]


class Mean(Column):
    """The mean of a frame column, optionally converted to a reporting unit."""

    def __init__(self, name: str, column: str, unit: str | None = None, **kwargs):
        super().__init__(name, **kwargs)
        self.column = column
        self.unit = unit

    def _mean(self, rows: pd.DataFrame) -> float:
        if self.column not in rows.columns:
            raise ValueError(
                f"Mean '{self.name}': column '{self.column}' is not in the frame. "
                f"Available: {sorted(rows.columns)}."
            )
        return _mean(rows[self.column].to_numpy("float64")) * _unit_factor(self.unit)

    def compute(self, group: Group) -> object:
        return self._mean(group.rows)

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return self._mean(group.rows)


class ResidualRMS(Column):
    """The RMS of one or both residual components, in a reporting unit.

    ``where`` restricts the rows the RMS is taken over, the way :class:`Count`
    does, so a table can report the scatter of the rows a fit kept beside the
    scatter of the rows it discarded.
    """

    def __init__(
        self,
        name: str,
        components: Sequence[str] = ("residual_first_rad", "residual_second_rad"),
        unit: str | None = None,
        where: str | None = None,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.components = list(components)
        self.unit = unit
        self.where = where

    def _rms(self, rows: pd.DataFrame) -> float:
        missing = [column for column in self.components if column not in rows.columns]
        if missing:
            raise ValueError(
                f"ResidualRMS '{self.name}': column(s) {missing} are not in the frame. "
                f"Available: {sorted(rows.columns)}."
            )
        if self.where:
            rows = rows.query(self.where)
        values = np.concatenate([rows[column].to_numpy("float64") for column in self.components])
        return _rms(values) * _unit_factor(self.unit)

    def compute(self, group: Group) -> object:
        return self._rms(group.rows)

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return self._rms(group.rows)


class SigmaStat(Column):
    """The min, median or max of a sigma column, in a reporting unit."""

    def __init__(
        self,
        name: str,
        column: str,
        stat: str = "median",
        unit: str | None = None,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        if stat not in ("min", "median", "max"):
            raise ValueError(f"SigmaStat '{name}': unknown stat '{stat}'.")
        self.column = column
        self.stat = stat
        self.unit = unit

    def _stat(self, rows: pd.DataFrame) -> float:
        if self.column not in rows.columns:
            raise ValueError(
                f"SigmaStat '{self.name}': column '{self.column}' is not in the frame. "
                f"Available: {sorted(rows.columns)}."
            )
        finite = _finite(rows[self.column].to_numpy("float64"))
        if finite.size == 0:
            return float("nan")
        value = {"min": np.min, "median": np.median, "max": np.max}[self.stat](finite)
        return float(value) * _unit_factor(self.unit)

    def compute(self, group: Group) -> object:
        return self._stat(group.rows)

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return self._stat(group.rows)


class EpochSpan(Column):
    """The time a group's observations span, in days or years.

    The observation count says how many measurements a dataset holds; the span
    says over what baseline.  A dataset of 874 observations over 872 nights and
    one of 874 over 15 nights carry very different information about a
    trajectory, and only the span tells them apart.

    The span is ``max(epoch) - min(epoch)`` over the group's rows, so it is a
    property of the group rather than of any one set.  A group with a single
    epoch spans zero days, which is a fact about the data rather than a missing
    value.

    ``epoch_tdb`` is TDB seconds since J2000, so the difference is in seconds and
    is converted here.  ``unit`` is ``"day"`` (default) or ``"year"``.
    """

    def __init__(self, name: str, column: str = "epoch_tdb", unit: str = "day", **kwargs):
        super().__init__(name, **kwargs)
        if unit not in ("day", "year"):
            raise ValueError(f"EpochSpan '{name}': unknown unit '{unit}'.")
        self.column = column
        self.unit = unit

    def _span(self, rows: pd.DataFrame) -> float:
        if self.column not in rows.columns:
            raise ValueError(
                f"EpochSpan '{self.name}': column '{self.column}' is not in the frame. "
                f"Available: {sorted(rows.columns)}."
            )
        epochs = _finite(rows[self.column].to_numpy("float64"))
        if epochs.size == 0:
            return float("nan")
        days = float(epochs.max() - epochs.min()) / SECONDS_PER_DAY
        return days / 365.25 if self.unit == "year" else days

    def compute(self, group: Group) -> object:
        return self._span(group.rows)

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return self._span(group.rows)


class Chi2(Column):
    """The exact chi-squared of a group, summed over its observation sets."""

    def compute(self, group: Group) -> object:
        chi2_per_set = group.context.chi2_per_set
        if chi2_per_set is None:
            raise ValueError(
                f"Chi2 '{self.name}': the table context carries no chi2_per_set. "
                "Use a row source that computes it."
            )
        if "set_index" not in group.rows.columns:
            raise ValueError(
                f"Chi2 '{self.name}': the frame has no 'set_index' column, so the "
                "group's sets cannot be identified."
            )
        total = 0.0
        for set_index in group.rows["set_index"].unique():
            value = chi2_per_set.get(int(set_index))
            if value is None:
                logger.warning(
                    "Chi2 '%s': set %s has no chi-squared; it contributes nothing.",
                    self.name,
                    set_index,
                )
                continue
            total += value
        return total

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return self.compute(group)


class ReducedChi2(Column):
    """``chi2 / dof``, with the degrees of freedom chosen by ``dof``.

    ``dof`` is ``"independent"`` (the group's ``n_independent`` column, i.e. the
    number of measurements the weight matrix leaves independent) or
    ``"nominal"`` (``2 N``, every observation counted separately).  The two are
    shown side by side so the effect of the clustering is visible rather than
    asserted.

    ``total_subtract_parameters`` subtracts the fitted parameter count from the
    total row's degrees of freedom.  The parameters are constrained by the whole
    fit, not by any one group, so a per-group row must not subtract them:
    removing ten parameters from a source with five observations would make its
    reduced chi-squared undefined for no good reason.
    """

    def __init__(
        self,
        name: str,
        chi2_column: str = "chi2",
        dof: str = "independent",
        independent_column: str = "n_independent",
        total_subtract_parameters: bool = False,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        if dof not in ("nominal", "independent"):
            raise ValueError(f"ReducedChi2 '{name}': unknown dof '{dof}'.")
        self.chi2_column = chi2_column
        self.dof = dof
        self.independent_column = independent_column
        self.total_subtract_parameters = bool(total_subtract_parameters)

    def _dof(self, group: Group, totals: Mapping[str, object] | None) -> float:
        if self.dof == "nominal":
            dof = 2.0 * len(group.rows)
        else:
            source = totals if totals is not None else group.values
            if self.independent_column not in source:
                raise ValueError(
                    f"ReducedChi2 '{self.name}': the table has no "
                    f"'{self.independent_column}' column to divide by. Add an "
                    "IndependentCount column before this one."
                )
            dof = float(source[self.independent_column])
        if totals is not None and self.total_subtract_parameters:
            dof -= int(group.context.n_parameters)
        return dof

    def compute(self, group: Group) -> object:
        dof = self._dof(group, None)
        if dof <= 0:
            return float("nan")
        return float(group.values[self.chi2_column]) / dof

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        dof = self._dof(group, totals)
        if dof <= 0:
            return float("nan")
        return float(totals[self.chi2_column]) / dof


class LjungBox(Column):
    """The Ljung-Box ``Q`` or ``p`` of a group's residual series.

    ``mode`` selects the series: ``"whitened"`` whitens the group's residuals
    against the applied weight matrix, ``"interleaved"`` interleaves the
    normalized components in epoch order, and ``"pooled"`` whitens the whole
    frame (for a one-row-per-strategy table).
    """

    def __init__(
        self,
        name: str,
        mode: str = "whitened",
        statistic: str = "q",
        lags: int = DEFAULT_LJUNG_BOX_LAGS,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        if mode not in ("whitened", "interleaved", "pooled"):
            raise ValueError(f"LjungBox '{name}': unknown mode '{mode}'.")
        if statistic not in ("q", "p"):
            raise ValueError(f"LjungBox '{name}': unknown statistic '{statistic}'.")
        self.mode = mode
        self.statistic = statistic
        self.lags = int(lags)

    def _series(self, group: Group) -> np.ndarray:
        context = group.context
        if self.mode == "interleaved":
            return interleaved_normalized_residuals(group.rows)
        if context.output is None or context.observations is None:
            raise ValueError(
                f"LjungBox '{self.name}': the table context carries no estimation "
                "output or observation collection, so the residuals cannot be whitened."
            )
        if self.mode == "pooled":
            from orbitdet.analysis.weight_calibration import whitened_residuals

            return whitened_residuals(
                context.output,
                context.observations,
                context.standard_frame,
                select=context.select,
            )
        return whitened_residuals_for(
            context.output,
            context.observations,
            context.standard_frame,
            group.rows.index,
            select=context.select,
        )

    def compute(self, group: Group) -> object:
        q, p = ljung_box(self._series(group), self.lags)
        return q if self.statistic == "q" else p

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return float("nan")


class NightCount(Column):
    """The number of gap-separated observation nights a group spans."""

    def __init__(
        self,
        name: str,
        gap_hours: float = DEFAULT_CLUSTER_GAP_HOURS,
        cluster_gaps: Mapping[str, float | None] | None = None,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.gap_hours = float(gap_hours)
        self.cluster_gaps = dict(cluster_gaps or {})

    def _count(self, rows: pd.DataFrame) -> int:
        if "set_index" not in rows.columns:
            raise ValueError(
                f"NightCount '{self.name}': the frame has no 'set_index' column, so "
                "the group's sets cannot be identified."
            )
        if "epoch_tdb" not in rows.columns:
            raise ValueError(f"NightCount '{self.name}': the frame has no 'epoch_tdb' column.")
        n_nights = 0
        for _, set_rows in rows.groupby("set_index", sort=True):
            gap = _gap_hours(_source_id(set_rows), self.cluster_gaps, self.gap_hours)
            if gap is None:
                n_nights += len(set_rows)
                continue
            n_nights += _n_clusters(set_rows["epoch_tdb"].to_numpy("float64"), gap * 3600.0)
        return n_nights

    def compute(self, group: Group) -> object:
        return self._count(group.rows)

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return self._count(group.rows)


class IndependentCount(Column):
    """The number of independent scalar measurements in a group.

    A set whose weight matrix is full (or block-diagonal) already models the
    correlation between its observations, so it contributes ``2 N``.  A set with
    diagonal weights contributes ``2 n_clusters``, or ``2 N`` when the source is
    not clustered.
    """

    def __init__(
        self,
        name: str,
        gap_hours: float = DEFAULT_CLUSTER_GAP_HOURS,
        cluster_gaps: Mapping[str, float | None] | None = None,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.gap_hours = float(gap_hours)
        self.cluster_gaps = dict(cluster_gaps or {})

    def _count(self, rows: pd.DataFrame, context) -> int:
        access = context.access if context is not None else None
        if access is None:
            raise ValueError(
                f"IndependentCount '{self.name}': the table context carries no access "
                "layer, so the weight-matrix type cannot be read."
            )
        if "set_index" not in rows.columns:
            raise ValueError(
                f"IndependentCount '{self.name}': the frame has no 'set_index' column."
            )
        n_independent = 0
        for set_index, set_rows in rows.groupby("set_index", sort=True):
            gap = _gap_hours(_source_id(set_rows), self.cluster_gaps, self.gap_hours)
            if access.has_full_weight_matrix(int(set_index)) or gap is None:
                n_independent += 2 * len(set_rows)
                continue
            n_independent += 2 * _n_clusters(
                set_rows["epoch_tdb"].to_numpy("float64"), gap * 3600.0
            )
        return n_independent

    def compute(self, group: Group) -> object:
        return self._count(group.rows, group.context)

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return self._count(group.rows, group.context)


#: Config ``type`` name to column class.
COLUMN_TYPES: dict[str, type[Column]] = {
    "FrameColumn": FrameColumn,
    "Count": Count,
    "DistinctCount": DistinctCount,
    "DistinctJoin": DistinctJoin,
    "EpochSpan": EpochSpan,
    "Ratio": Ratio,
    "SourceLabel": SourceLabel,
    "ComponentLabel": ComponentLabel,
    "Mean": Mean,
    "ResidualRMS": ResidualRMS,
    "SigmaStat": SigmaStat,
    "Chi2": Chi2,
    "ReducedChi2": ReducedChi2,
    "LjungBox": LjungBox,
    "NightCount": NightCount,
    "IndependentCount": IndependentCount,
}
