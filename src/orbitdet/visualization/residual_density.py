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

from orbitdet.visualization.base import (
    _fit_legend_width,
    _make_hover_formatter,
    _set_suptitle,
    finalize_layout,
    legend_enabled,
    legend_ncols,
    legend_position,
)
from orbitdet.visualization.residual_base import ResidualPlot, _cfg_get, _colormap

logger = logging.getLogger(__name__)

__all__ = ["ResidualDensity"]

#: Enclosed mass of a two-dimensional Gaussian inside *k* sigma.
#:
#: A 2D Gaussian integrates to ``1 - exp(-k^2 / 2)`` inside radius ``k``, which is
#: what makes a sigma band a fixed iso-proportion of the density rather than an
#: arbitrary contour level: 1 sigma encloses 39.3 %, 2 sigma 86.5 %, 3 sigma
#: 98.9 %.  Seaborn's ``levels`` are iso-proportions of the estimated density, so
#: these are the numbers to hand it.
SIGMA_ISO_PROPORTIONS: dict[int, float] = {k: 1.0 - np.exp(-0.5 * k * k) for k in (1, 2, 3)}


def _sigma_levels(sigmas) -> list[float]:
    """Return the iso-proportions of the requested sigma bands, ascending.

    Seaborn draws one contour per level and expects them in ``[0, 1]``, so the
    bands are returned as the enclosed-mass fractions rather than as radii.
    """
    unknown = [k for k in sigmas if k not in SIGMA_ISO_PROPORTIONS]
    if unknown:
        known = ", ".join(str(k) for k in sorted(SIGMA_ISO_PROPORTIONS))
        raise ValueError(f"Unknown sigma band(s) {unknown}. Known: {known}.")
    return [SIGMA_ISO_PROPORTIONS[int(k)] for k in sorted(sigmas)]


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


def _contour_extent(contour_sets, pad: float) -> tuple[float, float, float, float] | None:
    """Return the ``(x0, x1, y0, y1)`` box the drawn contours occupy.

    The axes are otherwise scaled to the *data*, so a handful of outliers
    stretches them and the contours - which describe the bulk of the sample -
    shrink into a small patch in the middle.  The contours are the message here,
    so the box is taken from them and padded by *pad* of its own size.

    Returns ``None`` when no contour carries a path, which leaves the axes to
    matplotlib rather than collapsing them to a point.
    """
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for contour_set in contour_sets:
        for path in contour_set.get_paths():
            vertices = path.vertices
            if vertices.size:
                xs.append(vertices[:, 0])
                ys.append(vertices[:, 1])
    if not xs:
        return None

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    x0, x1 = float(np.nanmin(x)), float(np.nanmax(x))
    y0, y1 = float(np.nanmin(y)), float(np.nanmax(y))
    if not (np.isfinite([x0, x1, y0, y1]).all() and x1 > x0 and y1 > y0):
        return None

    # Pad by a fraction of the larger span, so a wide cloud and a tall one get
    # the same visual margin rather than the same absolute one.
    margin = pad * max(x1 - x0, y1 - y0)
    return x0 - margin, x1 + margin, y0 - margin, y1 + margin


def _gaussian_curve(values, *, n_points: int = 200) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a normal distribution to *values* and return its curve.

    The marginal histograms bin the sample, so their shape depends on the bin
    count and a sparse cluster reads as a few tall bars rather than as a
    distribution.  A fitted normal is the same curve whatever the binning, and
    its width is the cluster's own scatter, which is what makes two datasets'
    spreads comparable.

    The fit is the sample mean and standard deviation rather than a maximum
    likelihood estimate: the marginals are drawn as densities, and the normal's
    density is parameterised by exactly those two moments.

    Returns ``(x, density)``, or ``None`` when the sample is too small or has no
    spread, in which case there is no curve to draw.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return None
    mean = float(values.mean())
    sigma = float(values.std(ddof=1))
    if not np.isfinite(sigma) or sigma <= 0.0:
        return None

    # Three sigma each side covers 99.7 % of the mass; beyond that the curve is
    # indistinguishable from zero and only stretches the axes.
    x = np.linspace(mean - 3.0 * sigma, mean + 3.0 * sigma, n_points)
    density = np.exp(-0.5 * ((x - mean) / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))
    return x, density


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
        levels = _cfg_get(plot_cfg, "styling", "levels", default=8)
        thresh = float(_cfg_get(plot_cfg, "styling", "thresh", default=0.05))
        bw_adjust = float(_cfg_get(plot_cfg, "styling", "bw_adjust", default=1.0))
        n_bins = int(_cfg_get(plot_cfg, "styling", "n_bins", default=30))
        fill = bool(_cfg_get(plot_cfg, "styling", "fill", default=True))
        alpha = float(_cfg_get(plot_cfg, "styling", "alpha", default=0.5))
        element = str(_cfg_get(plot_cfg, "styling", "hist_element", default="bars"))
        mean_marker = bool(_cfg_get(plot_cfg, "styling", "mean_marker", default=False))
        # ``marginal`` picks what the two marginal axes draw: the binned sample
        # (``"hist"``) or a normal fitted to each cluster (``"gaussian"``).  The
        # fit is the same curve whatever the bin count, so two datasets' spreads
        # are comparable; a histogram's shape moves with ``n_bins``.
        marginal = str(_cfg_get(plot_cfg, "styling", "marginal", default="hist"))
        # ``axes.limits`` scales the axes to the contours instead of to the data,
        # so a few outliers cannot shrink the contours into a patch.  ``"auto"``
        # is the default and keeps matplotlib's own data-driven limits.
        limits = str(_cfg_get(plot_cfg, "axes", "limits", default="auto"))
        limits_pad = float(_cfg_get(plot_cfg, "axes", "limits_pad", default=0.05))

        # ``levels`` is either a count (seaborn spaces that many iso-proportions
        # evenly between ``thresh`` and 1) or an explicit list of iso-proportions.
        # A list is what makes the contours mean something fixed: the sigma bands
        # are the enclosed-mass fractions of a 2D Gaussian, so the same contour
        # is "2 sigma" in every figure instead of "the sixth of eight evenly
        # spaced levels", which moves with the sample.
        if isinstance(levels, (list, tuple)) or hasattr(levels, "__iter__"):
            levels = [float(level) for level in levels]
        else:
            levels = int(levels)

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

        # The contour sets are kept so the axes can be scaled to them below.
        # ``kdeplot`` returns the axes, not the sets, so they are read back off
        # the axes once it has drawn.
        contours_before = len(grid.ax_joint.collections)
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
        contour_sets = list(grid.ax_joint.collections[contours_before:])

        # A scatter point at each cluster's mean, so the centre of the cloud is
        # readable without tracing the innermost contour.  It is drawn as a
        # filled point with a contrasting edge rather than as a cross: the point
        # is the same kind of mark as the data, so it reads as "the centre of
        # this cloud" rather than as an annotation, and the edge keeps it visible
        # where it sits on top of the contours.  It is not labelled, because the
        # legend already names the cluster and a second entry per cluster would
        # double it.
        if mean_marker:
            for label, color in zip(hue_order, palette, strict=True):
                rows = frame.loc[frame[group_column] == label]
                grid.ax_joint.scatter(
                    float(rows[first_col].mean()),
                    float(rows[second_col].mean()),
                    s=45,
                    marker="o",
                    color=color,
                    edgecolors="black",
                    linewidths=0.8,
                    alpha=0.5,
                    zorder=6,
                )

        for axis, column, ax in (
            ("x", first_col, grid.ax_marg_x),
            ("y", second_col, grid.ax_marg_y),
        ):
            if marginal == "gaussian":
                # One fitted normal per cluster, drawn in the cluster's colour.
                # The curve is the cluster's own scatter, so a wide dataset and a
                # narrow one are told apart by the width of the curve rather than
                # by the height of a bar, which the binning decides.
                for label, color in zip(hue_order, palette, strict=True):
                    curve = _gaussian_curve(frame.loc[frame[group_column] == label, column])
                    if curve is None:
                        continue
                    x, density = curve
                    if axis == "y":
                        ax.plot(density, x, color=color, linewidth=1.4)
                    else:
                        ax.plot(x, density, color=color, linewidth=1.4)
            elif marginal == "hist":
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
                    # ``fill`` is the same switch the contours read, so a figure
                    # that asks for outlines gets them on the marginals too.
                    # Filled bars of several clusters overplot each other and the
                    # colours mix; outlines stay readable however many clusters
                    # there are.
                    fill=fill,
                    alpha=alpha,
                    legend=False,
                )
            else:
                raise ValueError(f"Unknown styling.marginal '{marginal}'. Known: hist, gaussian.")

        # Scale the axes to the contours rather than to the data.  A handful of
        # outliers otherwise stretches the axes and the contours - which describe
        # the bulk of the sample - shrink into a small patch in the middle.  The
        # marginals share their axes with the joint, so setting the joint limits
        # narrows the histograms to the same window.
        if limits == "contours":
            extent = _contour_extent(contour_sets, limits_pad)
            if extent is not None:
                x0, x1, y0, y1 = extent
                grid.ax_joint.set_xlim(x0, x1)
                grid.ax_joint.set_ylim(y0, y1)
        elif limits != "auto":
            raise ValueError(f"Unknown axes.limits '{limits}'. Known: auto, contours.")

        title = self._suptitle(frame, "title", "")

        x_label = _cfg_get(plot_cfg, "axes", "x_label", default=f"RA Residual [{unit}]")
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default=f"DEC Residual [{unit}]")
        grid.ax_joint.set_xlabel(x_label)
        grid.ax_joint.set_ylabel(y_label)
        _set_suptitle(grid.figure, title)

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

            if legend_enabled(plot_cfg):
                if legend_position(plot_cfg, default="bottom") == "panel":
                    # ``panel`` keeps the legend inside the joint axes, anchored
                    # to the configured corner.
                    grid.ax_joint.legend(
                        handles,
                        labels,
                        ncols=legend_ncols(plot_cfg),
                        loc=str(_cfg_get(plot_cfg, "legend", "loc", default="upper right")),
                    )
                else:
                    # ``legend.ncols`` is an upper bound: observatory names are
                    # long, so a three-column legend can be wider than the page.
                    # Reduce the column count until the measured legend fits.
                    figure_legend = _fit_legend_width(
                        grid.figure,
                        lambda ncols: grid.figure.legend(
                            handles,
                            labels,
                            ncols=ncols,
                            loc="lower center",
                            bbox_to_anchor=(0.5, 0.005),
                        ),
                        legend_ncols(plot_cfg),
                    )
                    figure_legend.set_title(None)
                    legend_height = (
                        figure_legend.get_window_extent().height / grid.figure.bbox.height
                    )

        # ``JointGrid`` already ran ``tight_layout``, but that was before the
        # suptitle and the legend existed, so both would overlap the marginal
        # histograms.  Re-run it with a rectangle that reserves room for them.
        bottom = legend_height + 0.02 if legend_height else 0.02
        finalize_layout(grid.figure, rect=(0.0, bottom, 1.0, 0.96))

        return grid.figure, grid.ax_joint
