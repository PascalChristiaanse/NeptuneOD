"""Shared base class for the observation-driven residual plots.

Every plot in this family is driven by exactly one :class:`ObservationAccess`
and exactly one figure configuration block.  The block is passed directly as
``cfg`` (the contents of ``conf/figures/<name>.yaml``), so there is no
``use_figure_name`` routing: a plotter always draws a single figure from a
single config.

The base class owns the plumbing that used to be copy-pasted into every
subclass:

* reading ``group_by``, ``unit``, ``include_rejected`` and ``plot_outliers``
  from the config,
* resolving the clustering columns and rendering group labels,
* building the analysis frame and dropping rejected rows,
* the shared legend / styling / suptitle helpers.

Subclasses only implement :meth:`Plot._make_figure`.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from omegaconf import DictConfig

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.frames import analysis_frame
from orbitdet.preprocessing.observatories import (
    OBSERVATORY_INFO_FILE,
    load_observatories,
    normalize_observatory_code,
    observatories_file_path,
)
from orbitdet.visualization.base import (
    Plot,
    _snake_case,
    add_figure_legend,
    add_figure_legend_groups,
    legend_enabled,
    legend_position,
)
from orbitdet.visualization.base import legend_ncols as legend_ncols_from_cfg
from orbitdet.visualization.palettes import PALETTES

logger = logging.getLogger(__name__)

#: Marker shapes cycled through for successive clusters.
MARKER_TYPES = ["o", "s", "D", "^", "v", "<", ">", "P", "X"]

#: Observatory catalogue, relative to the repository root.
_CATALOGUE_RELATIVE_PATH = Path("data") / "other" / OBSERVATORY_INFO_FILE


def _observatory_catalogue() -> Path | None:
    """Locate ``observatories.txt``, or ``None`` when it is not available.

    The configured path wins; a figure run from the repository falls back to
    ``data/other/observatories.txt`` so the legend can name the stations without
    the caller having to configure the catalogue first.
    """
    try:
        return observatories_file_path()
    except FileNotFoundError:
        pass
    for parent in Path(__file__).resolve().parents:
        candidate = parent / _CATALOGUE_RELATIVE_PATH
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=4)
def _observatory_names(path: str) -> dict[str, str]:
    """Map zero-padded MPC code to observatory name, read from ``path``."""
    try:
        frame = load_observatories(path)
    except (OSError, ValueError, KeyError):
        logger.debug("Could not read the observatory catalogue at %s.", path)
        return {}
    if "name" not in frame.columns:
        return {}
    return {str(code): str(name) for code, name in frame["name"].items()}


def _observatory_label(code) -> str:
    """Render an observatory code as ``Name (code)``, or the bare code.

    Codes with no catalogue entry - spacecraft such as ``"Gaia"``, or any code
    when the catalogue is unavailable - are returned unchanged.
    """
    if isinstance(code, float) and code.is_integer():
        code = int(code)
    text = normalize_observatory_code(code)
    path = _observatory_catalogue()
    if path is not None:
        name = _observatory_names(str(path)).get(text)
        if name:
            return f"{name} ({text})"
    return text


#: LaTeX escapes a shared label mapping carries for the tables, and the plain
#: text a figure legend needs instead.  ``conf/tables/_source_labels.yaml`` is
#: written for LaTeX (``Walker \& Harrington``), because the tables emit it
#: verbatim; matplotlib renders a backslash literally under mathtext, so a legend
#: built from the same mapping would print ``\&``.
_LATEX_UNESCAPES: tuple[tuple[str, str], ...] = (
    (r"\&", "&"),
    (r"\%", "%"),
    (r"\#", "#"),
    (r"\_", "_"),
)


def _legend_text(text: str) -> str:
    """Adapt a shared label mapping's LaTeX escapes to the active text renderer.

    Only the characters :func:`~orbitdet.analysis.tables.latex.escape_latex`
    escapes are undone, so a label that is already plain text - or that carries
    its own mathtext - passes through unchanged.  Under ``text.usetex`` the
    escapes are what LaTeX needs, so the label is returned as written.
    """
    if plt.rcParams.get("text.usetex"):
        return text
    for escaped, plain in _LATEX_UNESCAPES:
        text = text.replace(escaped, plain)
    return text


def _colormap(cfg) -> plt.matplotlib.colors.Colormap:
    """Resolve ``styling.palette`` or ``styling.cmap`` to a colormap.

    ``palette`` names one of :data:`~orbitdet.visualization.palettes.PALETTES`
    and is wrapped in a :class:`~matplotlib.colors.ListedColormap`, so the
    residual plotters cycle the same colours as the RSW and sweep figures.
    ``cmap`` names a matplotlib colormap and is kept for the figures that want a
    continuous scale.  ``palette`` wins when both are set.
    """
    name = _cfg_get(cfg, "styling", "palette", default=None)
    if name is not None:
        key = str(name)
        if key not in PALETTES:
            known = ", ".join(sorted(PALETTES))
            raise ValueError(f"Unknown palette '{key}'. Known: {known}.")
        return ListedColormap(PALETTES[key], name=key)
    return plt.get_cmap(_cfg_get(cfg, "styling", "cmap", default="tab10"))


def _cfg_get(cfg, *keys, default=None):
    """Read a nested config value, returning ``default`` when any key is missing."""
    cur = cfg
    for key in keys:
        if cur is None:
            return default
        try:
            cur = cur.get(key)
        except Exception:
            try:
                cur = cur[key]
            except Exception:
                return default
    return default if cur is None else cur


def _epoch_markers(cfg) -> list[dict]:
    """Read the configured epoch markers from a figure config.

    A marker is a vertical line at a fixed epoch, used to relate a residual
    series to an event in the mission timeline (Voyager 2's closest approach to
    Neptune, a manoeuvre, a tracking gap).  The config carries a list, so a
    figure can mark more than one event::

        epoch_markers:
          - epoch: "1989-08-25T16:00:00"
            label: "Closest Approach"
            color: "red"
            linestyle: "--"
            linewidth: 1.5

    ``epoch`` is an ISO-8601 string in TDB, matching the ``epoch_tdb`` column
    the residual axes are drawn against.  ``label`` is optional: without one the
    line is drawn but stays out of the legend.  ``alpha`` defaults to 1.0.  A
    single mapping is accepted as well as a list, so a figure with one marker
    need not write a list.

    Parameters
    ----------
    cfg : DictConfig | dict | None
        The figure's own configuration block.

    Returns
    -------
    list of dict
        One entry per marker, each with ``epoch`` (a :class:`pandas.Timestamp`),
        ``label``, ``color``, ``linestyle``, ``linewidth`` and ``alpha``.  Empty
        when the config declares no markers.
    """
    raw = _cfg_get(cfg, "epoch_markers", default=None)
    if not raw:
        return []

    # A single mapping is a one-marker figure; normalise it to a list so the
    # caller has one shape to handle.  ``keys`` is the discriminator rather than
    # ``get``: an OmegaConf ``ListConfig`` also has ``get``, so testing for it
    # would wrap a list in a list.
    if hasattr(raw, "keys") or isinstance(raw, dict):
        raw = [raw]

    markers = []
    for entry in raw:
        epoch = _cfg_get(entry, "epoch", default=None)
        if epoch is None:
            logger.warning("Skipping an epoch marker with no 'epoch' key.")
            continue
        markers.append(
            {
                "epoch": pd.Timestamp(str(epoch)),
                "label": _cfg_get(entry, "label", default=None),
                "color": _cfg_get(entry, "color", default="red"),
                "linestyle": _cfg_get(entry, "linestyle", default="--"),
                "linewidth": float(_cfg_get(entry, "linewidth", default=1.5)),
                "alpha": float(_cfg_get(entry, "alpha", default=1.0)),
            }
        )
    return markers


def _output_name(cfg) -> str | None:
    """Derive the output stem from ``output_file``, if the rule supplied one."""
    output_file = _cfg_get(cfg, "output_file", default=None)
    if not output_file:
        return None
    return Path(str(output_file)).stem


def _group_keys(frame, columns: list[str]) -> list:
    """Return the distinct group keys of *columns*, in sorted order.

    ``DataFrame.groupby`` yields a scalar key for a single column and a tuple for
    several, and pandas 3 warns that the scalar form is going away.  Normalising
    here keeps the callers on one shape and off the deprecation path.
    """
    keys = frame[columns].drop_duplicates().sort_values(columns, na_position="last")
    return [tuple(row) for row in keys.itertuples(index=False)]


def _marker_assignment(
    frame, group_cols: list[str], marker_cols: list[str], marker_types: list[str]
) -> dict[tuple, str]:
    """Assign one marker per ``marker_by`` value, unique within each colour group.

    A two-channel figure has more ``marker_by`` values than the marker cycle
    holds, so shapes must repeat.  Where they repeat matters: two series that
    share a colour are told apart by their marker alone, so a repeat *within* one
    colour makes them indistinguishable, while a repeat *across* colours is
    harmless because the colour already separates them.

    The assignment is therefore a greedy graph colouring: each ``marker_by``
    value takes the first shape no other value sharing one of its colour groups
    has taken.  A value that spans several colour groups (a source observed from
    two stations) is still one marker everywhere, so the marker legend stays
    exact.  Values are visited in sorted order, so the assignment is stable
    across runs and independent of draw order.

    Parameters
    ----------
    frame : pandas.DataFrame
        The analysis frame, already filtered to the plotted rows.
    group_cols, marker_cols : list of str
        The colour and marker grouping columns.
    marker_types : list of str
        The shapes to assign, in preference order.

    Returns
    -------
    dict
        ``marker_by`` key -> marker shape.  A colour group with more values than
        there are shapes falls back to cycling, which is the best it can do.
    """
    marker_keys = _group_keys(frame, marker_cols)
    if not marker_types:
        return {key: "o" for key in marker_keys}

    # Which colour groups each marker value appears in.
    appears: dict[tuple, set] = {key: set() for key in marker_keys}
    pairs = frame[group_cols + marker_cols].drop_duplicates()
    for row in pairs.itertuples(index=False):
        color_key = tuple(row[: len(group_cols)])
        marker_key = tuple(row[len(group_cols) :])
        appears[marker_key].add(color_key)

    taken: dict[tuple, set] = {}
    assignment: dict[tuple, str] = {}
    for position, marker_key in enumerate(marker_keys):
        groups = appears[marker_key]
        for marker in marker_types:
            if all(marker not in taken.get(group, ()) for group in groups):
                break
        else:
            # More values in one colour group than there are shapes: the repeat
            # is unavoidable, so cycle rather than leave the value unassigned.
            marker = marker_types[position % len(marker_types)]
        assignment[marker_key] = marker
        for group in groups:
            taken.setdefault(group, set()).add(marker)
    return assignment


class ResidualPlot(Plot):
    """Base class for plots driven by an :class:`ObservationAccess`.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (the contents of
        ``conf/figures/<name>.yaml``).  ``group_by``, ``unit``,
        ``include_rejected`` and ``plot_outliers`` are read from here;
        ``output_file``, when the rule passes it, names the output.
    access : ObservationAccess
        The access layer whose derived frame is plotted.
    """

    def __init__(self, cfg: DictConfig, access: ObservationAccess):
        super().__init__(cfg, name=_output_name(cfg))
        self.access = access

    # -- Configuration --------------------------------------------------

    @property
    def group_by(self) -> str | list[str] | None:
        """Standard-frame column(s) to cluster by, from the config."""
        return _cfg_get(self.cfg, "group_by", default=None)

    @property
    def marker_by(self) -> str | list[str] | None:
        """Standard-frame column(s) whose values select the marker shape.

        A figure that encodes two channels at once - colour for one column,
        marker shape for another - names the second column here::

            group_by: "observatory_code"   # colour
            marker_by: "source_set_id"     # marker shape

        The two channels are independent: a series is one combination of both
        columns, but its colour is chosen by ``group_by`` alone and its marker by
        ``marker_by`` alone, so two series that share a station share a colour and
        two that share a source share a marker.  The figure then carries one
        legend per channel, because a single legend cannot say which channel a
        row belongs to.

        Give the colour channel the column with fewer values: a palette has to
        supply one distinguishable colour per value, while the marker cycle may
        repeat shapes across colours.  See :func:`_marker_assignment` for how the
        repeats are placed so that no two series sharing a colour share a marker.

        Defaults to ``None``, which leaves the marker cycling with the series
        index as it always has.
        """
        return _cfg_get(self.cfg, "marker_by", default=None)

    @property
    def unit(self) -> str:
        """Display unit for the residual axis, from the config."""
        return _cfg_get(self.cfg, "axes", "unit", default="arcsec")

    @property
    def include_rejected(self) -> bool:
        """Whether rows removed by outlier rejection are kept in the frame."""
        return bool(_cfg_get(self.cfg, "include_rejected", default=False))

    @property
    def plot_outliers(self) -> bool:
        """Whether rows removed by outlier rejection may be drawn at all.

        ``include_rejected`` decides whether the rejected rows are *kept* in the
        frame; this decides whether they may reach the axes.  A figure that
        describes the fit's *output* - the post-fit residuals - sets this to
        ``false``, so a rejected observation never appears even when the access
        layer still carries it.  Defaults to ``true``, which leaves
        ``include_rejected`` in sole control.
        """
        return bool(_cfg_get(self.cfg, "plot_outliers", default=True))

    @property
    def select(self) -> str | None:
        """A pandas query scoping the rows plotted, from the config.

        A figure that must show only one class of observation - the ground-based
        residuals of a study that holds the spacecraft weighting fixed - names the
        query here rather than filtering in the plotter.

        The query is applied before grouping, so it decides which series exist.
        Writing it against a config key (``observatory_code == '${observatory}'``)
        is what lets one rule draw one figure per value of that key.
        """
        return _cfg_get(self.cfg, "select", default=None)

    @property
    def share_y(self) -> bool:
        """Whether the two panels share one y axis, from the config.

        Sharing the axis makes the two components directly comparable - the
        reader sees at a glance that one is measured far more precisely than the
        other.  It also forces both panels onto the wider component's scale, so a
        component with a much smaller spread is squeezed into a thin band.  Set
        ``axes.share_y: false`` when the components differ by orders of
        magnitude and each needs its own scale.
        """
        return bool(_cfg_get(self.cfg, "axes", "share_y", default=True))

    @property
    def group_labels(self) -> dict[str, str]:
        """Displayed names for the grouping values, from the config.

        A figure that groups by a column whose values are identifiers - the
        ``source_set_id`` of an academic source, an MPC code - names the display
        text here rather than printing the identifier::

            group_labels:
              nm0008: "Walker & Harrington (1988)"

        The mapping is keyed by the value the grouping column carries, so a
        figure can compose the same ``source_labels`` file the tables use.  A
        value with no entry falls back to the column's own rendering, so a
        partial mapping is allowed.
        """
        labels = _cfg_get(self.cfg, "group_labels", default=None)
        if not labels:
            return {}
        try:
            return {str(key): str(value) for key, value in labels.items()}
        except AttributeError:
            logger.warning("Ignoring 'group_labels': expected a mapping, got %r.", labels)
            return {}

    def _grouping(self) -> list[str]:
        """Resolve the clustering columns: config, then ``observatory_code``."""
        group_by = self.group_by
        if group_by is None:
            group_by = "observatory_code"
        return [group_by] if isinstance(group_by, str) else list(group_by)

    def _marker_grouping(self) -> list[str] | None:
        """Resolve the marker-shape columns, or ``None`` when unconfigured."""
        marker_by = self.marker_by
        if marker_by is None:
            return None
        return [marker_by] if isinstance(marker_by, str) else list(marker_by)

    def _series(self, frame) -> list[dict]:
        """Resolve the scatter series this figure draws, one per group.

        Without ``marker_by`` a series is one cluster of ``group_by`` and the
        marker cycles with the series index, which is the historical behaviour.
        With ``marker_by`` the two channels are resolved independently: the
        colour comes from the ``group_by`` value and the marker from the
        ``marker_by`` value, so a series is one *combination* of both and two
        series can share a colour or a marker.

        Each entry carries ``key`` and ``label`` (the ``group_by`` value and its
        rendered name), ``marker_key`` and ``marker_label`` (the ``marker_by``
        value and its rendered name), ``color``, ``marker`` and ``rows`` (the
        cluster's frame).  The two keys are what a caller needs to tell which
        channel a series belongs to; without ``marker_by`` they are the same.

        Parameters
        ----------
        frame : pandas.DataFrame
            The analysis frame, already filtered to the plotted rows.

        Returns
        -------
        list of dict
            One entry per series, in draw order.
        """
        group_cols = self._grouping()
        marker_cols = self._marker_grouping()
        self._require_columns(frame, group_cols)
        if marker_cols is not None:
            self._require_columns(frame, marker_cols)

        colors, marker_size, marker_types = self._styling()

        if marker_cols is None:
            series = []
            for index, (key, cluster) in enumerate(
                frame.groupby(group_cols, dropna=False, sort=True)
            ):
                label = self._group_label(key, group_cols)
                series.append(
                    {
                        "key": key,
                        "marker_key": key,
                        "color": colors(index % colors.N),
                        "marker": marker_types[index % len(marker_types)],
                        "label": label,
                        "marker_label": label,
                        "rows": cluster,
                    }
                )
            return series

        # Two channels: the colour is keyed on ``group_by`` alone and the marker
        # on ``marker_by`` alone, so both are resolved from the *distinct* values
        # of their own column rather than from the series index.  ``ngroup``
        # numbers the groups in sorted order, which keeps the assignment stable
        # across runs and independent of draw order - and, unlike a dict keyed on
        # the values, it survives a missing value, which is never equal to itself.
        color_index = frame.groupby(group_cols, dropna=False, sort=True).ngroup()
        marker_of = _marker_assignment(frame, group_cols, marker_cols, marker_types)

        series = []
        for key, cluster in frame.groupby(group_cols + marker_cols, dropna=False, sort=True):
            color_key = key[: len(group_cols)]
            marker_key = key[len(group_cols) :]
            first = cluster.index[0]
            series.append(
                {
                    "key": color_key,
                    "marker_key": marker_key,
                    "color": colors(int(color_index.loc[first]) % colors.N),
                    "marker": marker_of[marker_key],
                    "label": self._group_label(color_key, group_cols),
                    "marker_label": self._group_label(marker_key, marker_cols),
                    "rows": cluster,
                }
            )
        return series

    def _channel_legend_groups(self, frame) -> list[tuple]:
        """Build one legend group per encoding channel.

        A figure with ``marker_by`` encodes two columns, so it gets two legends:
        one naming the colours (``group_by``) and one naming the markers
        (``marker_by``).  A figure without it keeps the single legend the
        plotters have always drawn, so this returns one group.

        Parameters
        ----------
        frame : pandas.DataFrame
            The analysis frame, already filtered to the plotted rows.

        Returns
        -------
        list of (str | None, list, list)
            ``(title, handles, labels)`` per legend, in draw order.
        """
        group_cols = self._grouping()
        marker_cols = self._marker_grouping()
        colors, marker_size, marker_types = self._styling()
        # ``scatter`` takes an area in points squared while ``Line2D`` takes a
        # diameter in points, so the proxy is sized from the square root.
        proxy_size = float(np.sqrt(float(marker_size)))

        if marker_cols is None:
            handles, labels = [], []
            for index, key in enumerate(_group_keys(frame, group_cols)):
                handles.append(
                    Line2D(
                        [],
                        [],
                        color=colors(index % colors.N),
                        marker=marker_types[index % len(marker_types)],
                        markersize=proxy_size,
                        linestyle="none",
                    )
                )
                labels.append(self._group_label(key, group_cols))
            return [(None, handles, labels)]

        color_keys = _group_keys(frame, group_cols)
        marker_keys = _group_keys(frame, marker_cols)

        color_handles, color_labels = [], []
        for index, key in enumerate(color_keys):
            color_handles.append(
                Line2D(
                    [],
                    [],
                    color=colors(index % colors.N),
                    marker="o",
                    markersize=proxy_size,
                    linestyle="none",
                )
            )
            color_labels.append(self._group_label(key, group_cols))

        marker_handles, marker_labels = [], []
        marker_of = _marker_assignment(frame, group_cols, marker_cols, marker_types)
        # A marker repeats across colours, so the shape alone does not identify a
        # value.  Each entry is drawn in the colour of the station it was observed
        # from, which is what the reader has to combine with the shape anyway; a
        # value observed from several stations is drawn in the first one's colour
        # and the legend says so.
        color_of = {key: colors(index % colors.N) for index, key in enumerate(color_keys)}
        first_color = {}
        for row in frame[group_cols + marker_cols].drop_duplicates().itertuples(index=False):
            color_key = tuple(row[: len(group_cols)])
            marker_key = tuple(row[len(group_cols) :])
            first_color.setdefault(marker_key, color_key)

        for key in marker_keys:
            marker_handles.append(
                Line2D(
                    [],
                    [],
                    color=color_of[first_color[key]],
                    marker=marker_of[key],
                    markersize=proxy_size,
                    linestyle="none",
                )
            )
            marker_labels.append(self._group_label(key, marker_cols))

        return [
            (self._channel_title("group_by", group_cols), color_handles, color_labels),
            (self._channel_title("marker_by", marker_cols), marker_handles, marker_labels),
        ]

    def _channel_title(self, key: str, columns: list[str]) -> str | None:
        """Resolve the legend title for one encoding channel.

        Configured per channel, so a figure can name the columns in the reader's
        terms rather than in the frame's::

            legend:
              titles:
                group_by: "Source"
                marker_by: "Observatory"

        Defaults to ``None``, which leaves the legend untitled.
        """
        title = _cfg_get(self.cfg, "legend", "titles", key, default=None)
        return None if title is None else str(title)

    # -- Frame ----------------------------------------------------------

    def _frame(self, *, unit: str | None, scan: bool, normalized: bool):
        """Return the analysis frame, filtered to the rows this plot should show."""
        return self._frame_for(self.access, unit=unit, scan=scan, normalized=normalized)

    def _frame_for(self, access, *, unit: str | None, scan: bool, normalized: bool):
        """Return one access layer's analysis frame, filtered to the plotted rows.

        Split out from :meth:`_frame` so a plotter that overlays several access
        layers can build each one's frame with the same filtering.
        """
        frame = analysis_frame(access, unit=unit, scan=scan, normalized=normalized)
        # ``plot_outliers: false`` wins over ``include_rejected: true``: a figure
        # that must not show the discarded rows says so once, rather than relying
        # on every access layer it is handed to have dropped them already.
        if "rejected" in frame.columns and not (self.include_rejected and self.plot_outliers):
            frame = frame.loc[~frame["rejected"].astype(bool)]
        select = self.select
        if select:
            frame = frame.query(str(select))
        return frame

    def _require_columns(self, frame, columns: list[str]) -> None:
        """Raise if any of ``columns`` is missing from ``frame``."""
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise ValueError(
                f"Grouping column(s) {missing} are not in the standard frame. "
                f"Available columns: {sorted(frame.columns)}."
            )

    # -- Labels ---------------------------------------------------------

    def _group_label(self, key, columns: list[str]) -> str:
        """Render a groupby key as a legend label.

        An ``observatory_code`` cluster is rendered as ``Name (code)`` from the
        MPC catalogue, so the legend names the station instead of only its code.
        A value the config names in ``group_labels`` is rendered as that name,
        which is how a figure groups by ``source_set_id`` and still shows the
        citation rather than the identifier.  The mapping is written for the
        tables, so its LaTeX escapes are undone for the legend.

        A ``source_set_id`` with no override falls back to the parsed
        ``reference_key``, so a figure names the paper without the config having
        to repeat what the descriptor already states.
        """
        values = key if isinstance(key, tuple) else (key,)
        labels = self.group_labels

        def render(column: str, value) -> str:
            override = labels.get(str(value))
            if override is not None:
                return _legend_text(override)
            if column == "observatory_code":
                return _observatory_label(value)
            if column == "source_set_id":
                return _legend_text(self._source_label(value))
            return str(value)

        if len(columns) == 1:
            return render(columns[0], values[0])
        return ", ".join(
            f"{column}={render(column, value)}"
            for column, value in zip(columns, values, strict=True)
        )

    def _source_label(self, source_set_id) -> str:
        """Return the parsed citation of one source, or the identifier.

        Reads the access layer's frame rather than the plotted one, so a source
        the figure filters out still resolves.  The frame is the authority: a
        figure that groups by ``source_set_id`` should not need a hand-written
        mapping to name the paper.

        Only ``reference_key`` is consulted.  A legend has room for a citation,
        not for a wrapped author list, so the ``reference`` fallback the tables
        use would print a paragraph; the identifier is the better answer there.
        """
        frame = getattr(self.access, "frame", None)
        if frame is None or "source_set_id" not in frame.columns:
            return str(source_set_id)
        rows = frame.loc[frame["source_set_id"] == source_set_id]
        if rows.empty or "reference_key" not in rows.columns:
            return str(source_set_id)
        values = rows["reference_key"].dropna()
        if values.empty:
            return str(source_set_id)
        return str(values.iloc[0]).strip() or str(source_set_id)

    def _target_name(self, frame) -> str:
        """Return the observed object's name for the suptitle, or ``"target"``."""
        if "observed_object" in frame.columns and not frame["observed_object"].dropna().empty:
            return str(frame["observed_object"].dropna().iloc[0])
        return "target"

    def _suptitle(self, frame, key: str, default: str) -> str:
        """Resolve and format the suptitle."""
        suptitle = _cfg_get(self.cfg, "titles", key, default=default)
        try:
            if isinstance(suptitle, str):
                suptitle = suptitle.format(target_name=self._target_name(frame))
        except Exception:
            pass
        return suptitle

    # -- Styling --------------------------------------------------------

    def _styling(self) -> tuple:
        """Return ``(colors, marker_size, marker_types)`` from the config."""
        colors = _colormap(self.cfg)
        marker_size = _cfg_get(self.cfg, "styling", "marker_size", default=30)
        return colors, marker_size, MARKER_TYPES

    def _legend(self, ax: plt.Axes) -> None:
        """Apply the configured legend layout to an axes.

        Honours ``legend.enabled`` and ``legend.position``: with ``"bottom"``
        the entries move to one figure legend centred below the axes, instead of
        an axes-anchored legend that can overlap the tick labels.
        """
        if not legend_enabled(self.cfg):
            return

        if legend_position(self.cfg) == "bottom":
            # The plotters call this once per panel; the bottom placement is a
            # single figure legend, so only the first call draws it.
            if ax.figure.legends:
                return
            handles, labels = ax.get_legend_handles_labels()
            add_figure_legend(ax.figure, handles, labels, self.cfg)
            return

        legend_ncols = legend_ncols_from_cfg(self.cfg)
        bbox = _cfg_get(self.cfg, "legend", "bbox_to_anchor", default={"x": 0.5, "y": -0.15})
        try:
            # Hydra hands a mapping as a ``DictConfig``, not a ``dict``, so the
            # keys are read through ``_cfg_get`` rather than by type.
            if hasattr(bbox, "get"):
                bbox_tuple = (
                    float(_cfg_get(bbox, "x", default=0.5)),
                    float(_cfg_get(bbox, "y", default=-0.15)),
                )
            else:
                bbox_tuple = tuple(float(x) for x in bbox)
        except Exception:
            bbox_tuple = (0.5, -0.15)
        ax.legend(ncols=legend_ncols, loc="upper center", bbox_to_anchor=bbox_tuple)

    def _draw_epoch_markers(self, axs) -> list:
        """Draw the configured epoch markers on every panel.

        The markers come from ``epoch_markers`` in the figure config (see
        :func:`_epoch_markers`).  They are drawn on each panel rather than only
        the first, because the panels share an x axis: a line on one panel alone
        would read as a feature of that component.

        The returned proxies are meant for :meth:`_figure_legend`'s ``extra``
        argument.  A labelled marker is drawn without a matplotlib label, so it
        cannot leak into the per-axes handles; the proxy carries the legend entry
        instead, which keeps the entry count right when several markers share a
        label.

        Parameters
        ----------
        axs : sequence of plt.Axes
            The panels to draw on.

        Returns
        -------
        list of (Line2D, str)
            Legend proxies for the labelled markers, in config order.
        """
        markers = _epoch_markers(self.cfg)
        if not markers:
            return []

        proxies = []
        for marker in markers:
            for ax in axs:
                # ``axvline`` would enter the x autoscale, so a marker outside the
                # data's span would stretch the axis and squash the observations
                # into a strip.  ``scalex=False`` alone is not enough: the axes
                # transform still reports an x branch, so the line lands in
                # ``dataLim`` and the next ``autoscale_view`` - which the layout
                # engine may trigger - picks it up again.  The x interval is
                # therefore saved and restored around the draw, leaving the axis
                # sized by the data alone.
                x_interval = ax.dataLim.intervalx.copy()
                ax.plot(
                    [marker["epoch"], marker["epoch"]],
                    [0.0, 1.0],
                    transform=ax.get_xaxis_transform(),
                    scalex=False,
                    scaley=False,
                    color=marker["color"],
                    linestyle=marker["linestyle"],
                    linewidth=marker["linewidth"],
                    alpha=marker["alpha"],
                    zorder=0,
                )
                ax.dataLim.intervalx = x_interval
            if marker["label"]:
                proxies.append(
                    (
                        Line2D(
                            [],
                            [],
                            color=marker["color"],
                            linestyle=marker["linestyle"],
                            linewidth=marker["linewidth"],
                            alpha=marker["alpha"],
                        ),
                        marker["label"],
                    )
                )
        return proxies

    def _figure_legend(
        self, fig: plt.Figure, ax: plt.Axes, extra=None, frame=None, color_by_palette=False
    ) -> None:
        """Draw the figure's legend(s) below the axes.

        A figure with several panels shares one set of series, so it gets one
        legend rather than one per panel.  The entries are taken from ``ax``
        (the first panel, which carries every series) and the legend is anchored
        below the figure, where it cannot overlap either panel's x-axis labels.

        A figure that encodes two channels (``group_by`` for colour,
        ``marker_by`` for marker shape) gets one legend per channel, stacked
        below the axes: a single legend cannot say which channel a row belongs
        to.  The channel legends are built from the frame rather than from the
        axes' handles, because the axes carry one handle per *combination* of
        the two columns and the legends name each column's values once.

        The layout is resolved with ``constrained`` layout so the legend is
        measured and the axes are shrunk to make room for it; a fixed
        ``bbox_to_anchor`` cannot do that, because the legend's height depends on
        how many entries and columns the figure has.

        ``legend.ncols`` is an upper bound: observatory names are long, so a
        three-column legend can be wider than the page.  The column count is
        reduced until the measured legend fits the figure width.

        Parameters
        ----------
        fig, ax : plt.Figure, plt.Axes
            The figure and the panel whose labelled artists supply the entries.
        extra : sequence of (handle, label), optional
            Additional entries appended after the axes' own.  Used by plotters
            whose extra series are drawn without a label (an overlay marker, a
            threshold band) and so would otherwise be missing from the legend.
        frame : pandas.DataFrame, optional
            The plotted frame.  Required to build the per-channel legends; a
            figure without ``marker_by`` falls back to the axes' handles.
        color_by_palette : bool, optional
            Build the entries from the palette rather than from the axes'
            handles.  A plotter whose points are coloured by a *continuous*
            variable - the scatter, which colours by epoch - would otherwise
            tint each entry with one arbitrary value of that variable, which
            reads as if the series were that colour.  The shape is what
            identifies a series there, so the entries carry the shape and a
            palette colour.  Requires *frame*.
        """
        if not legend_enabled(self.cfg):
            return

        if color_by_palette:
            if frame is None:
                raise ValueError("color_by_palette needs the plotted frame.")
            # ``_channel_legend_groups`` with no ``marker_by`` is exactly the
            # palette-coloured, shape-cycling legend this needs.
            _, handles, labels = self._channel_legend_groups(frame)[0]
            if extra:
                for handle, label in extra:
                    handles.append(handle)
                    labels.append(label)
            if not handles:
                return
            if legend_position(self.cfg, default="bottom") == "panel":
                ax.legend(
                    handles,
                    labels,
                    ncols=legend_ncols_from_cfg(self.cfg),
                    loc=str(_cfg_get(self.cfg, "legend", "loc", default="upper right")),
                    frameon=False,
                )
                return
            add_figure_legend(fig, handles, labels, self.cfg, extra_kwargs={"frameon": False})
            return

        if self._marker_grouping() is not None and frame is not None:
            groups = self._channel_legend_groups(frame)
            if extra:
                # The extra entries belong to the series, so they join the first
                # (colour) legend rather than getting a third one.
                title, handles, labels = groups[0]
                for handle, label in extra:
                    handles.append(handle)
                    labels.append(label)
                groups[0] = (title, handles, labels)
            if legend_position(self.cfg, default="bottom") == "panel":
                ax.legend(
                    groups[0][1],
                    groups[0][2],
                    ncols=legend_ncols_from_cfg(self.cfg),
                    loc=str(_cfg_get(self.cfg, "legend", "loc", default="upper right")),
                    frameon=False,
                )
                return
            add_figure_legend_groups(fig, groups, self.cfg, extra_kwargs={"frameon": False})
            return

        handles, labels = ax.get_legend_handles_labels()
        if extra:
            for handle, label in extra:
                handles.append(handle)
                labels.append(label)
        if not handles:
            return

        if legend_position(self.cfg, default="bottom") == "panel":
            # ``panel`` keeps the legend inside the axes, anchored to the
            # configured corner, for figures where the bottom band is needed
            # for something else.
            ax.legend(
                handles,
                labels,
                ncols=legend_ncols_from_cfg(self.cfg),
                loc=str(_cfg_get(self.cfg, "legend", "loc", default="upper right")),
                frameon=False,
            )
            return

        add_figure_legend(fig, handles, labels, self.cfg, extra_kwargs={"frameon": False})


__all__ = [
    "ResidualPlot",
    "MARKER_TYPES",
    "_cfg_get",
    "_epoch_markers",
    "_colormap",
    "_observatory_label",
    "_output_name",
    "_snake_case",
]
