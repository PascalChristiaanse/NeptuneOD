"""RA-vs-Dec residual point-density contours with marginal histograms.

Consumes an :class:`~orbitdet.analysis.access.ObservationAccess` - the standard
observation frame joined to the live observation sets - so the residuals and the
clustering column come from one tidy frame instead of a per-set walk over the
collection's link ends.

Where :class:`~orbitdet.visualization.residual_scatter.ResidualScatter` draws one
marker per observation, this plot draws the *density* of those points: a
two-dimensional kernel density estimate in the joint axes, with the RA and Dec
marginal distributions as histograms above and to the right.  That makes a
dense, overlapping cloud readable without overplotting.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap

from orbitdet.visualization.base import _make_hover_formatter
from orbitdet.visualization.residual_base import ResidualPlot, _cfg_get, _colormap

logger = logging.getLogger(__name__)

__all__ = ["ResidualDensity"]


def _group_colors(cmap, n: int) -> list:
    """Sample *n* discrete colours from a colormap.

    A ``styling.palette`` resolves to a
    :class:`~matplotlib.colors.ListedColormap`, whose entries are cycled.  A
    continuous ``styling.cmap`` is sampled evenly across its range instead, so
    successive clusters stay distinguishable.
    """
    if isinstance(cmap, ListedColormap):
        return [cmap(index % cmap.N) for index in range(n)]
    if n <= 1:
        return [cmap(0.0)]
    return [cmap(index / (n - 1)) for index in range(n)]


class ResidualDensity(ResidualPlot):
    """Point-density contours of the RA and Dec residuals.

    Each cluster (by default ``observatory_code``) gets its own filled contour
    set in the joint axes and its own histogram on both marginal axes, so the
    shape of the cloud and the one-dimensional distributions can be read
    together.  The contours are iso-proportions of each cluster's own density
    (``common_norm=False``), so a small cluster is not hidden by a large one.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
        ``group_by``, ``axes.unit`` and ``include_rejected`` are read from here.
    access : ObservationAccess
        The access layer whose derived frame is plotted.
    """

    def _group_series(self, frame, group_cols: list[str]) -> pd.Series:
        """Return one legend label per frame row, aligned to ``frame.index``."""
        labels = pd.Series(index=frame.index, dtype=object)
        for key, cluster in frame.groupby(group_cols, dropna=False, sort=True):
            labels.loc[cluster.index] = self._group_label(key, group_cols)
        return labels

    def _make_figure(self):
        plot_cfg = self.cfg
        fig_w, fig_h = self._figure_size()

        unit = self.unit

        # One tidy frame: standard columns + residual/weight/sigma + unit columns.
        frame = self._frame(unit=unit, scan=False, normalized=False)

        first_col = f"residual_first_rad_{unit}"
        second_col = f"residual_second_rad_{unit}"
        if first_col not in frame.columns or second_col not in frame.columns:
            raise ValueError(
                f"Analysis frame has no '{first_col}'/'{second_col}' column; "
                f"cannot plot residuals in unit '{unit}'."
            )

        group_cols = self._grouping()
        self._require_columns(frame, group_cols)

        # Drop the rows neither the KDE nor the histograms can use, once, so the
        # joint and marginal views describe exactly the same sample.
        first = frame[first_col].to_numpy("float64")
        second = frame[second_col].to_numpy("float64")
        frame = frame.loc[np.isfinite(first) & np.isfinite(second)].copy()
        if frame.empty:
            raise ValueError(
                f"Analysis frame has no finite '{first_col}'/'{second_col}' rows; "
                "cannot estimate a point density."
            )

        group_column = "_residual_density_group"
        frame[group_column] = self._group_series(frame, group_cols)
        frame = frame.loc[frame[group_column].notna()]

        # A density estimate needs at least two points; a lone observation has
        # no shape to contour, so it is dropped rather than crashing the KDE.
        counts = frame[group_column].value_counts()
        sparse = sorted(counts[counts < 2].index)
        if sparse:
            logger.warning(
                "Skipping cluster(s) %s: fewer than two finite residuals, so no "
                "density can be estimated.",
                ", ".join(str(label) for label in sparse),
            )
            frame = frame.loc[~frame[group_column].isin(sparse)]
        if frame.empty:
            raise ValueError(
                "Every cluster has fewer than two finite residuals; "
                "cannot estimate a point density."
            )

        hue_order = sorted(frame[group_column].unique())
        palette = _group_colors(_colormap(plot_cfg), len(hue_order))

        ratio = int(_cfg_get(plot_cfg, "styling", "ratio", default=5))
        space = float(_cfg_get(plot_cfg, "styling", "space", default=0.2))
        levels = int(_cfg_get(plot_cfg, "styling", "levels", default=8))
        thresh = float(_cfg_get(plot_cfg, "styling", "thresh", default=0.05))
        bw_adjust = float(_cfg_get(plot_cfg, "styling", "bw_adjust", default=1.0))
        n_bins = int(_cfg_get(plot_cfg, "styling", "n_bins", default=30))
        fill = bool(_cfg_get(plot_cfg, "styling", "fill", default=True))
        alpha = float(_cfg_get(plot_cfg, "styling", "alpha", default=0.5))
        element = str(_cfg_get(plot_cfg, "styling", "hist_element", default="bars"))

        # ``JointGrid`` lays itself out with ``tight_layout``, which the journal
        # style's constrained-layout rcParam would override (and warn about), so
        # the grid is built with that rcParam disabled for this figure only.
        with plt.rc_context({"figure.constrained_layout.use": False}):
            grid = sns.JointGrid(
                data=frame,
                x=first_col,
                y=second_col,
                height=fig_h,
                ratio=ratio,
                space=space,
                dropna=True,
            )
        grid.figure.set_size_inches(fig_w, fig_h)

        sns.kdeplot(
            data=frame,
            x=first_col,
            y=second_col,
            hue=group_column,
            hue_order=hue_order,
            palette=palette,
            ax=grid.ax_joint,
            levels=levels,
            thresh=thresh,
            bw_adjust=bw_adjust,
            fill=fill,
            alpha=alpha,
            common_norm=False,
            warn_singular=False,
        )

        for axis, column, ax in (
            ("x", first_col, grid.ax_marg_x),
            ("y", second_col, grid.ax_marg_y),
        ):
            sns.histplot(
                data=frame,
                **{axis: column},
                hue=group_column,
                hue_order=hue_order,
                palette=palette,
                ax=ax,
                bins=n_bins,
                stat="density",
                common_norm=False,
                element=element,
                fill=True,
                alpha=alpha,
                legend=False,
            )

        title = self._suptitle(frame, "title", "RA vs DEC Residual Density for {target_name}")

        x_label = _cfg_get(plot_cfg, "axes", "x_label", default=f"RA Residual [{unit}]")
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default=f"DEC Residual [{unit}]")
        grid.ax_joint.set_xlabel(x_label)
        grid.ax_joint.set_ylabel(y_label)
        grid.figure.suptitle(title)

        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default=f"RA Residual [{unit}]")
        hover_y_label = _cfg_get(
            plot_cfg, "axes", "hover_y_label", default=f"DEC Residual [{unit}]"
        )
        grid.ax_joint.format_coord = _make_hover_formatter(
            hover_x_label, hover_y_label, datetime_x=False
        )

        # ``kdeplot`` builds the legend from patch handles, and titles it with the
        # internal hue column, which is not a user-facing name.
        #
        # The legend is attached to the *figure*, not the joint axes: an
        # axes-fraction anchor below the axes is not accounted for by
        # ``tight_layout``, and on a full-page figure the legend then lands off
        # the canvas and makes the layout pass fail outright.  A figure legend
        # is measured in figure coordinates, so the reserved band below can be
        # sized from its actual height.
        legend = grid.ax_joint.get_legend()
        legend_height = 0.0
        if legend is not None:
            handles = list(legend.legend_handles)
            labels = [text.get_text() for text in legend.get_texts()]
            legend.remove()

            # ``legend.ncols`` is an upper bound: observatory names are long, so
            # a three-column legend can be wider than the page.  Reduce the
            # column count until the measured legend fits the figure width.
            figure_legend = None
            max_ncols = int(_cfg_get(plot_cfg, "legend", "ncols", default=2))
            for ncols in range(max(1, max_ncols), 0, -1):
                if figure_legend is not None:
                    figure_legend.remove()
                figure_legend = grid.figure.legend(
                    handles,
                    labels,
                    ncols=ncols,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 0.005),
                )
                figure_legend.set_title(None)
                grid.figure.canvas.draw()
                width = figure_legend.get_window_extent().width
                if width <= grid.figure.bbox.width:
                    break
            legend_height = figure_legend.get_window_extent().height / grid.figure.bbox.height

        # ``JointGrid`` already ran ``tight_layout``, but that was before the
        # suptitle and the legend existed, so both would overlap the marginal
        # histograms.  Re-run it with a rectangle that reserves room for them.
        bottom = legend_height + 0.02 if legend_height else 0.02
        grid.figure.tight_layout(rect=(0.0, bottom, 1.0, 0.96))

        return grid.figure, grid.ax_joint
