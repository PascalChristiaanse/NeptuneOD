"""Shared base class for the observation-driven residual plots.

Every plot in this family is driven by exactly one :class:`ObservationAccess`
and exactly one figure configuration block.  The block is passed directly as
``cfg`` (the contents of ``conf/figures/<name>.yaml``), so there is no
``use_figure_name`` routing: a plotter always draws a single figure from a
single config.

The base class owns the plumbing that used to be copy-pasted into every
subclass:

* reading ``group_by``, ``unit`` and ``include_rejected`` from the config,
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
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from omegaconf import DictConfig

from orbitdet.analysis import ObservationAccess, analysis_frame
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
    line is drawn but stays out of the legend.  A single mapping is accepted as
    well as a list, so a figure with one marker need not write a list.

    Parameters
    ----------
    cfg : DictConfig | dict | None
        The figure's own configuration block.

    Returns
    -------
    list of dict
        One entry per marker, each with ``epoch`` (a :class:`pandas.Timestamp`),
        ``label``, ``color``, ``linestyle`` and ``linewidth``.  Empty when the
        config declares no markers.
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
            }
        )
    return markers


def _output_name(cfg) -> str | None:
    """Derive the output stem from the config's ``output_file``, if present."""
    output_file = _cfg_get(cfg, "output_file", default=None)
    if not output_file:
        return None
    return Path(str(output_file)).stem


class ResidualPlot(Plot):
    """Base class for plots driven by an :class:`ObservationAccess`.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (the contents of
        ``conf/figures/<name>.yaml``).  ``group_by``, ``unit`` and
        ``include_rejected`` are read from here; ``output_file`` names the
        output.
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
    def unit(self) -> str:
        """Display unit for the residual axis, from the config."""
        return _cfg_get(self.cfg, "axes", "unit", default="arcsec")

    @property
    def include_rejected(self) -> bool:
        """Whether rows removed by outlier rejection are plotted."""
        return bool(_cfg_get(self.cfg, "include_rejected", default=False))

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

    def _grouping(self) -> list[str]:
        """Resolve the clustering columns: config, then ``observatory_code``."""
        group_by = self.group_by
        if group_by is None:
            group_by = "observatory_code"
        return [group_by] if isinstance(group_by, str) else list(group_by)

    # -- Frame ----------------------------------------------------------

    def _frame(self, *, unit: str | None, scan: bool, normalized: bool):
        """Return the analysis frame, filtered to the rows this plot should show."""
        frame = analysis_frame(self.access, unit=unit, scan=scan, normalized=normalized)
        if not self.include_rejected and "rejected" in frame.columns:
            frame = frame.loc[~frame["rejected"].astype(bool)]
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

    @staticmethod
    def _group_label(key, columns: list[str]) -> str:
        """Render a groupby key as a legend label.

        An ``observatory_code`` cluster is rendered as ``Name (code)`` from the
        MPC catalogue, so the legend names the station instead of only its code.
        """
        values = key if isinstance(key, tuple) else (key,)
        if len(columns) == 1:
            if columns[0] == "observatory_code":
                return _observatory_label(values[0])
            return str(values[0])
        return ", ".join(
            f"{column}={_observatory_label(value) if column == 'observatory_code' else value}"
            for column, value in zip(columns, values, strict=True)
        )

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
                ax.axvline(
                    marker["epoch"],
                    color=marker["color"],
                    linestyle=marker["linestyle"],
                    linewidth=marker["linewidth"],
                    zorder=1,
                )
            if marker["label"]:
                proxies.append(
                    (
                        Line2D(
                            [],
                            [],
                            color=marker["color"],
                            linestyle=marker["linestyle"],
                            linewidth=marker["linewidth"],
                        ),
                        marker["label"],
                    )
                )
        return proxies

    def _figure_legend(self, fig: plt.Figure, ax: plt.Axes, extra=None) -> None:
        """Draw one legend for the whole figure, below the axes.

        A figure with several panels shares one set of series, so it gets one
        legend rather than one per panel.  The entries are taken from ``ax``
        (the first panel, which carries every series) and the legend is anchored
        below the figure, where it cannot overlap either panel's x-axis labels.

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
        """
        if not legend_enabled(self.cfg):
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
