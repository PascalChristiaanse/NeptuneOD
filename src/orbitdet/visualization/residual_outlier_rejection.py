"""Outlier-rejection diagnostic: accepted vs rejected residuals over epoch.

The residual plotters draw the fit's *input* set, so a rejected observation
simply disappears.  This figure draws both halves on the same axes - accepted
observations in the cluster colours, rejected ones as red crosses - so the
filter's effect can be checked by eye: the crosses should sit outside the
threshold band and the accepted points inside it.

Where the rejected rows come from
---------------------------------
The outlier-rejection stage saves the *post-rejection* collection as
``filtered_observations.tudat``.  The access layer derives its ``rejected``
column by diffing each set's epochs against the standard frame, so building an
access layer from that file marks exactly the rows the engine removed.  The
collection stage's own output is the *pre*-rejection collection and carries no
rejected rows at all, which is why this figure cannot read it.
"""

from __future__ import annotations

import logging

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from orbitdet.observations.selection import compile_selection
from orbitdet.visualization.base import _make_hover_formatter, _set_suptitle
from orbitdet.visualization.residual_base import ResidualPlot, _cfg_get

logger = logging.getLogger(__name__)

__all__ = ["ResidualOutlierRejection"]


def _seconds_since_j2000_to_datetimes(seconds_since_j2000):
    return pd.to_datetime(
        seconds_since_j2000,
        unit="s",
        origin=pd.Timestamp("2000-01-01T12:00:00"),
    )


def _configure_datetime_axis(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


class ResidualOutlierRejection(ResidualPlot):
    """Accepted and rejected residuals over epoch, with the threshold band.

    Two panels (first and second residual component) sharing one y axis, as in
    :class:`~orbitdet.visualization.Residuals`.  Accepted observations are drawn
    in the cluster colours; rejected ones are overlaid as red crosses at a
    higher z-order so they stay visible on top of the accepted cloud.

    The threshold lines are read from ``outlier_rejection.strategies`` in the
    figure config, so the band drawn is the band the engine actually applied.
    A strategy scoped with ``select:`` applies to a subset of the observations,
    so its threshold is drawn only when the plotted frame holds a row the query
    matches - the same test the engine applies to a set.  A figure showing only
    Voyager 2 therefore draws the 5" band and not the 1.5" one that scopes it
    out.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
        ``group_by``, ``axes.unit`` and ``include_rejected`` are read from here,
        plus ``outlier_rejection.strategies`` for the threshold lines.
    access : ObservationAccess
        The access layer built from the *post-rejection* collection, so its
        ``rejected`` column is populated.
    """

    def _thresholds(self, frame) -> list[tuple[float, str | None]]:
        """Return ``(threshold_arcsec, select_query)`` per applicable strategy.

        ``select_query`` is ``None`` for an unscoped strategy, which applies to
        every observation.  A scoped strategy is kept only when *frame* holds a
        row its query matches, which is the same test the outlier engine applies
        to a set: a threshold that scopes out every plotted observation is not a
        band this figure can draw.
        """
        strategies = _cfg_get(self.cfg, "outlier_rejection", "strategies", default=None)
        if not strategies:
            return []

        thresholds: list[tuple[float, str | None]] = []
        for strategy in strategies:
            if str(_cfg_get(strategy, "type", default="")) != "residual_threshold":
                continue
            value = _cfg_get(strategy, "threshold_arcsec", default=None)
            if value is None:
                continue
            select = _cfg_get(strategy, "select", default=None)
            if select is not None and not compile_selection(select).matches(frame):
                continue
            thresholds.append((float(value), select))
        return thresholds

    def _make_figure(self):
        plot_cfg = self.cfg
        fig_w, fig_h = self._figure_size()
        fig, axs = plt.subplots(1, 2, figsize=(fig_w, fig_h), sharey=True, layout="constrained")

        unit = self.unit

        # ``include_rejected`` must be on: the rejected rows are the point of the
        # figure.  The frame is taken unfiltered and split below, so the two
        # halves are drawn from one consistent sample.
        frame = self._frame(unit=unit, scan=False, normalized=False)

        first_col = f"residual_first_rad_{unit}"
        second_col = f"residual_second_rad_{unit}"
        if first_col not in frame.columns or second_col not in frame.columns:
            raise ValueError(
                f"Analysis frame has no '{first_col}'/'{second_col}' column; "
                f"cannot plot residuals in unit '{unit}'."
            )
        if "rejected" not in frame.columns:
            raise ValueError(
                "Analysis frame has no 'rejected' column, so the accepted and "
                "rejected observations cannot be separated.  Build the access "
                "layer from the post-rejection collection the outlier-rejection "
                "stage writes (filtered_observations.tudat)."
            )

        group_cols = self._grouping()
        self._require_columns(frame, group_cols)

        rejected_mask = frame["rejected"].astype(bool)
        n_rejected = int(rejected_mask.sum())
        n_total = len(frame)
        if n_rejected == 0:
            logger.warning(
                "No rejected observations in the frame; the figure will show the "
                "accepted set only.  Check that the access layer was built from "
                "the post-rejection collection."
            )

        colors, marker_size, marker_types = self._styling()
        rejected_color = _cfg_get(plot_cfg, "styling", "rejected_color", default="red")
        rejected_marker = _cfg_get(plot_cfg, "styling", "rejected_marker", default="x")
        rejected_size = float(_cfg_get(plot_cfg, "styling", "rejected_size", default=80))
        # ``scatter`` takes an area in points squared while ``Line2D`` takes a
        # diameter in points, so the legend proxy is sized from the square root
        # of the marker area unless the config names a size explicitly.
        legend_marker_size = _cfg_get(plot_cfg, "styling", "legend_marker_size", default=None)
        if legend_marker_size is None:
            legend_marker_size = float(np.sqrt(rejected_size))
        else:
            legend_marker_size = float(legend_marker_size)
        rejected_alpha = float(_cfg_get(plot_cfg, "styling", "rejected_alpha", default=0.9))
        rejected_zorder = float(_cfg_get(plot_cfg, "styling", "rejected_zorder", default=5))

        accepted = frame.loc[~rejected_mask]
        rejected = frame.loc[rejected_mask]

        for index, (key, cluster) in enumerate(
            accepted.groupby(group_cols, dropna=False, sort=True)
        ):
            color = colors(index % colors.N)
            marker = marker_types[index % len(marker_types)]
            label = self._group_label(key, group_cols)

            epochs = _seconds_since_j2000_to_datetimes(cluster["epoch_tdb"].to_numpy("float64"))
            for ax, column in zip(axs, (first_col, second_col)):
                ax.scatter(
                    epochs,
                    cluster[column].to_numpy("float64"),
                    marker=marker,
                    s=marker_size,
                    color=color,
                    alpha=0.5,
                    label=label,
                )

        if n_rejected:
            epochs = _seconds_since_j2000_to_datetimes(rejected["epoch_tdb"].to_numpy("float64"))
            for ax, column in zip(axs, (first_col, second_col)):
                ax.scatter(
                    epochs,
                    rejected[column].to_numpy("float64"),
                    marker=rejected_marker,
                    s=rejected_size,
                    color=rejected_color,
                    alpha=rejected_alpha,
                    zorder=rejected_zorder,
                )

        # Threshold band.  A scoped strategy is drawn thinner and labelled with
        # its query, because it does not apply to every observation.
        threshold_color = _cfg_get(plot_cfg, "styling", "threshold_color", default="red")
        threshold_alpha = float(_cfg_get(plot_cfg, "styling", "threshold_alpha", default=0.4))
        threshold_style = _cfg_get(plot_cfg, "styling", "threshold_style", default="--")
        for value, select in self._thresholds(frame):
            for ax in axs:
                for level in (value, -value):
                    ax.axhline(
                        level,
                        color=threshold_color,
                        linestyle=threshold_style,
                        alpha=threshold_alpha,
                        linewidth=1.0,
                    )

        axs[0].set_title(_cfg_get(plot_cfg, "titles", "first", default="Right Ascension"))
        axs[1].set_title(_cfg_get(plot_cfg, "titles", "second", default="Declination"))
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default=f"Residual [{unit}]")
        axs[0].set_ylabel(y_label)
        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        for ax in axs:
            ax.set_xlabel(x_label)
            _configure_datetime_axis(ax)

        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default="Epoch")
        hover_y_label = _cfg_get(plot_cfg, "axes", "hover_y_label", default=f"Residual [{unit}]")
        fmt = _make_hover_formatter(hover_x_label, hover_y_label)
        axs[0].format_coord = fmt
        axs[1].format_coord = fmt

        # One legend for the figure: the cluster entries plus a single rejected
        # entry, so the crosses are named without repeating them per cluster.
        # The rejected overlay carries no label of its own (it is one artist for
        # every cluster), so its entry is passed to the helper explicitly.
        extra = []
        if n_rejected:
            extra.append(
                (
                    Line2D(
                        [],
                        [],
                        marker=rejected_marker,
                        color=rejected_color,
                        linestyle="None",
                        markersize=legend_marker_size,
                    ),
                    f"Rejected ({n_rejected})",
                )
            )
        # Event markers (e.g. Voyager 2's Triton encounter) are drawn on both
        # panels and enter the legend through the proxies, so they sit alongside
        # the series rather than replacing them.
        extra.extend(self._draw_epoch_markers(axs))
        self._figure_legend(fig, axs[0], extra=extra or None)

        suptitle = _cfg_get(
            plot_cfg,
            "titles",
            "suptitle",
            default="",
        )
        try:
            if isinstance(suptitle, str):
                suptitle = suptitle.format(
                    target_name=self._target_name(frame),
                    n_accepted=n_total - n_rejected,
                    n_rejected=n_rejected,
                    n_total=n_total,
                )
        except Exception:
            pass
        _set_suptitle(fig, suptitle)

        return fig, axs
