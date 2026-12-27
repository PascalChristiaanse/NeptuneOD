"""Corner-plot view of an estimation output's covariance.

One figure shows the same covariance three ways, in the layout of a corner
plot built on a :class:`seaborn.PairGrid`:

* **diagonal** — the formal 1σ standard deviation of each parameter,
* **lower triangle** — the pairwise covariance ellipses,
* **upper triangle** — the pairwise correlation coefficient.

The redundancy is deliberate.  The ellipse shows the *shape* of a pair's
uncertainty, the correlation number quantifies it, and the diagonal gives the
scale each pair is normalized by, so a reader can move between the three
without consulting another figure.

Everything is derived from one matrix.  When ``rotate_to_rsw`` is set the
covariance is rotated into the RSW frame first and the correlations are
recomputed from the rotated matrix, so the lower and upper triangles always
describe the same matrix (the correlations of the inertial matrix would not
match the rotated ellipses).
"""

from __future__ import annotations

import functools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.textpath import TextPath
from tudatpy.dynamics import environment as env
from tudatpy.estimation import estimation_analysis as est_an

from orbitdet.reproducibility import RuntimeContext
from orbitdet.visualization.base import _set_suptitle
from orbitdet.visualization.covariance_ellipses import (
    _get_inertial_state_at_epoch,
    _rotate_covariance_to_rsw,
)
from orbitdet.visualization.estimation_base import EstimationPlot, _cfg_get


def _unshare_axes(ax) -> None:
    """Detach *ax* from the grid's shared x/y groups.

    ``PairGrid`` always builds its axes with ``sharex=True, sharey=True``, and
    matplotlib offers no public way to undo that (``Axes.sharex`` documents
    "it is not possible to unshare axes").  Every cell in this figure has its
    own units — a standard deviation, an ellipse extent, a correlation — so the
    sharing is undone by removing the axes from the shared groups and clearing
    the back-references that propagate limits between siblings.
    """
    for name in ("x", "y"):
        ax._shared_axes[name].remove(ax)
        setattr(ax, f"_share{name}", None)


def _correlations_from_covariance(covariance: np.ndarray) -> np.ndarray:
    """Normalize a covariance matrix into a correlation matrix.

    Parameters
    ----------
    covariance : np.ndarray
        NxN covariance matrix.

    Returns
    -------
    np.ndarray
        NxN correlation matrix with unit diagonal.  Entries whose standard
        deviation is zero (an unestimated or degenerate parameter) are set to
        zero rather than ``nan``, so the heatmap stays drawable.
    """
    sigma = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    denominator = np.outer(sigma, sigma)
    with np.errstate(divide="ignore", invalid="ignore"):
        correlations = np.where(denominator > 0.0, covariance / denominator, 0.0)
    return np.clip(correlations, -1.0, 1.0)


#: Space reserved around the grid, in inches, for the axis labels and the
#: colourbar.  Fixed in inches rather than figure fractions so that a smaller
#: page shrinks the cells rather than the labels: a quarter-A4 page and a full
#: page then differ only in how much room each cell gets.
_GRID_MARGIN_LEFT_INCHES = 0.42
_GRID_MARGIN_BOTTOM_INCHES = 0.42
#: The right margin holds the colourbar, its tick labels and its axis label.
_GRID_MARGIN_RIGHT_INCHES = 0.95
_GRID_MARGIN_TOP_INCHES = 0.12

#: Gap between the grid and the colourbar, and the colourbar's own width.
_COLORBAR_GAP_INCHES = 0.06
_COLORBAR_WIDTH_INCHES = 0.10

#: Smallest annotation font size that stays legible in print.
_MIN_ANNOTATION_FONTSIZE = 6.0

#: Fraction of a cell an annotation may occupy.  ``TextPath`` measures the
#: glyph outlines, which come out a few percent narrower than the rendered
#: text, so the budget is kept below the full cell width.
_ANNOTATION_WIDTH_FRACTION = 0.88

#: Gap between neighbouring cells, as a fraction of the cell size.
_GRID_WSPACE = 0.08
_GRID_HSPACE = 0.08


def _grid_layout(
    figure_width: float, figure_height: float
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Return the grid and colourbar rectangles, in figure fractions.

    The grid is laid out explicitly rather than with ``constrained`` layout.
    Constrained layout gives up ("axes sizes collapsed to zero") when a
    colourbar shares the grid's space on a small page, and then the whole grid
    overlaps the colourbar; fixed margins cannot collapse.  The colourbar gets
    its own axes for the same reason: sharing the grid's axes would take width
    from the cells, which is what made a quarter-A4 page unusable.
    """
    left = _GRID_MARGIN_LEFT_INCHES / figure_width
    bottom = _GRID_MARGIN_BOTTOM_INCHES / figure_height
    right = 1.0 - _GRID_MARGIN_RIGHT_INCHES / figure_width
    top = 1.0 - _GRID_MARGIN_TOP_INCHES / figure_height
    colorbar = (
        right + _COLORBAR_GAP_INCHES / figure_width,
        bottom + 0.25 * (top - bottom),
        _COLORBAR_WIDTH_INCHES / figure_width,
        0.5 * (top - bottom),
    )
    return (left, bottom, right, top), colorbar


def _fit_fontsize(
    text: str, cell_width_inches: float, preferred: float, minimum: float = 4.0
) -> float:
    """Largest font size at or below *preferred* that keeps *text* inside a cell.

    A corner plot puts one annotation in every cell, so the font has to follow
    the cell size.  At a quarter-A4 page a ten-parameter grid leaves about a
    third of an inch per cell, and the fixed 7-9 pt the annotations used to
    request overflowed it, drawing the labels over their neighbours.  The width
    is measured with ``TextPath`` rather than guessed, so the same code keeps
    the labels inside the cells at every paper size.
    """
    if cell_width_inches <= 0.0:
        return preferred
    # ``TextPath`` measures the string at a font size of 1 pt, so its width is
    # the number of points the text needs per point of font size.
    points_per_point = TextPath((0.0, 0.0), text, size=1.0).get_extents().width
    if points_per_point <= 0.0:
        return preferred
    budget = cell_width_inches * _ANNOTATION_WIDTH_FRACTION
    fitting = budget * 72.0 / points_per_point
    return float(max(minimum, min(preferred, fitting)))


def _standard_deviation_label(std: float, cell_width_inches: float) -> tuple[str, float]:
    """Pick the most precise σ label that still fits the cell legibly.

    The diagonal cell is the narrowest place a number has to go, and how much
    room it has depends on the paper size: a half-A4 page fits ``2.361e-04`` at
    the preferred 7 pt, a quarter-A4 page only fits ``2.4e-04``.  Rather than
    shrink the font until it is unreadable, the format loses significant digits
    first and the font only shrinks when even the shortest form overflows.
    """
    text = f"{std:.3e}"
    fontsize = _fit_fontsize(text, cell_width_inches, preferred=7.0)
    for fmt in (".2e", ".1e"):
        if fontsize >= _MIN_ANNOTATION_FONTSIZE:
            break
        text = f"{std:{fmt}}"
        fontsize = _fit_fontsize(text, cell_width_inches, preferred=7.0)
    return text, fontsize


def _plot_standard_deviation(
    ax, std: float, max_std: float, *, cell_width_inches: float
) -> None:
    """Draw one diagonal cell: a bar for the parameter's formal 1σ deviation.

    The y axis is shared across the diagonal (``0`` to ``max_std``) so the bars
    are directly comparable: a parameter whose bar is twice as tall is twice as
    uncertain, which a per-cell autoscaled axis would hide.  The parameter's
    name is not repeated here — the outer row/column labels already name it.
    """
    if not np.isfinite(std):
        ax.text(
            0.5,
            0.5,
            "n/a",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7,
            color="0.4",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    ax.bar([0.0], [std], width=0.6, color="steelblue", edgecolor="navy")
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(0.0, max_std * 1.25 if max_std > 0.0 else 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    text, fontsize = _standard_deviation_label(std, cell_width_inches)
    # The label sits at the top of the cell rather than above the bar: the bar
    # of the most uncertain parameter reaches the top of the shared y axis, so
    # a label anchored to the bar would be drawn outside the cell.
    ax.text(
        0.5,
        0.97,
        text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=fontsize,
    )


def _plot_covariance_ellipse(
    x,
    y,
    *,
    covariance: np.ndarray,
    index_of: dict[str, int],
    n_sigma: float,
    cell_width_inches: float = 0.0,
    ax=None,
    color=None,
    label=None,
    **kwargs,
) -> None:
    """Draw one lower-triangle cell: the ``n_sigma`` ellipse of a parameter pair.

    Seaborn calls this with the two column series and the target axes made
    current, so the cell is recovered from the series names.
    """
    ax = plt.gca() if ax is None else ax
    i = index_of[y.name]
    j = index_of[x.name]

    sub_covariance = np.array(
        [
            [covariance[i, i], covariance[i, j]],
            [covariance[j, i], covariance[j, j]],
        ]
    )

    if not np.all(np.isfinite(sub_covariance)):
        # A fit whose normal matrix could not be inverted has no covariance to
        # draw.  Say so in the cell rather than letting the ellipse geometry
        # produce NaN limits, which would abort the whole figure.
        ax.text(
            0.5,
            0.5,
            "no covariance",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=_fit_fontsize("no covariance", cell_width_inches, preferred=7.0),
            color="0.4",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    eigenvalues, eigenvectors = np.linalg.eigh(sub_covariance)
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    major = n_sigma * np.sqrt(eigenvalues[1])
    minor = n_sigma * np.sqrt(eigenvalues[0])
    angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))

    ax.add_patch(
        Ellipse(
            xy=(0.0, 0.0),
            width=2.0 * major,
            height=2.0 * minor,
            angle=angle,
            facecolor="steelblue",
            edgecolor="navy",
            alpha=0.4,
            linewidth=1.5,
        )
    )

    # Symmetric limits around the origin, so the ellipse is centred in the cell
    # and its size is comparable with the neighbouring cells.
    extent = max(major, minor) * 1.3
    if extent <= 0.0:
        extent = 1.0
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_aspect("equal")

    ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=0)
    ax.axvline(0.0, color="0.6", linewidth=0.6, zorder=0)
    ax.tick_params(labelsize=7)


def _plot_correlation_cell(
    x,
    y,
    *,
    correlations: np.ndarray,
    index_of: dict[str, int],
    cmap,
    annotate: bool,
    decimal_places: int,
    cell_width_inches: float = 0.0,
    ax=None,
    color=None,
    label=None,
    **kwargs,
) -> None:
    """Draw one upper-triangle cell: a colour-coded correlation coefficient.

    The cell is painted in axes coordinates, so it fills the panel regardless of
    the data limits seaborn may have set.
    """
    ax = plt.gca() if ax is None else ax
    i = index_of[y.name]
    j = index_of[x.name]
    value = float(correlations[i, j])

    if not np.isfinite(value):
        # Same case as the ellipse: no covariance, so no correlation to colour.
        ax.add_patch(
            Rectangle(
                (0.0, 0.0),
                1.0,
                1.0,
                transform=ax.transAxes,
                facecolor="0.92",
                edgecolor="white",
                linewidth=0.5,
            )
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        return

    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            transform=ax.transAxes,
            facecolor=cmap((value + 1.0) / 2.0),
            edgecolor="white",
            linewidth=0.5,
        )
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])

    if annotate:
        text_color = "white" if abs(value) > 0.6 else "black"
        text = f"{value:.{decimal_places}f}"
        ax.text(
            0.5,
            0.5,
            text,
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=text_color,
            fontsize=_fit_fontsize(text, cell_width_inches, preferred=9.0),
        )


class CovarianceCorrelationPairGrid(EstimationPlot):
    """Corner plot of the covariance: σ on the diagonal, ellipses below, correlations above.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
        Supported keys: ``rotate_to_rsw``, ``body_name``, ``central_body_name``,
        ``parameter_names``, ``n_sigma``, ``annotation``, ``decimal_places``,
        ``cmap``, ``figure.paper_size``, ``figure.width``, ``figure.height``.
    estimation_output : est_an.EstimationOutput
        The estimation output whose covariance matrix is plotted.
    bodies : env.SystemOfBodies
        The system of bodies, used to define the RSW frame when rotating.
    ctx : RuntimeContext
        The runtime context, providing the reference epoch for the RSW frame.
    """

    requires_environment = True
    uses_parameter_names = True

    def __init__(
        self,
        cfg,
        estimation_output: est_an.EstimationOutput,
        bodies: env.SystemOfBodies,
        ctx: RuntimeContext,
    ):
        super().__init__(cfg, estimation_output)
        self.bodies = bodies
        self.ctx = ctx

    def _make_figure(self):
        plot_cfg = self.cfg
        covariance = self.estimation_output.covariance
        n_params = covariance.shape[0]

        # Default parameter names: RSW frame (the default is to rotate).
        default_names = ["R", "S", "W", "v_R", "v_S", "v_W"]
        parameter_names = self._parameter_names(n_params, default_names)

        # Optionally rotate to the RSW frame, exactly as CovarianceEllipses does.
        rotate_to_rsw = _cfg_get(plot_cfg, "rotate_to_rsw", default=True)
        if rotate_to_rsw:
            body_name = _cfg_get(plot_cfg, "body_name", default="Triton")
            central_body_name = _cfg_get(plot_cfg, "central_body_name", default="Neptune")
            inertial_state = _get_inertial_state_at_epoch(
                self.bodies, body_name, central_body_name, self.ctx.start_epoch
            )
            plot_covariance = _rotate_covariance_to_rsw(covariance, inertial_state)
        else:
            plot_covariance = covariance

        # Correlations are recomputed from the plotted matrix, so the upper
        # triangle describes the same matrix as the rotated ellipses.
        correlations = _correlations_from_covariance(plot_covariance)
        standard_deviations = np.sqrt(np.clip(np.diag(plot_covariance), 0.0, None))
        # A fit whose normal matrix could not be inverted has a non-finite
        # covariance, so the deviations are NaN.  Fall back to zero so the
        # diagonal cells stay drawable; the ellipse and correlation cells say
        # "no covariance" in place of a value.
        finite_deviations = standard_deviations[np.isfinite(standard_deviations)]
        max_std = float(np.max(finite_deviations)) if finite_deviations.size else 0.0

        # PairGrid needs a DataFrame to lay out the grid.  The values are never
        # drawn; the column names are only used to recover the (row, column)
        # index of each cell.  Internal keys keep the grid working even when two
        # parameters share a display name.
        keys = [f"p{i}" for i in range(n_params)]
        index_of = {key: i for i, key in enumerate(keys)}
        data = pd.DataFrame(correlations, columns=keys, index=keys)

        # ``figure.width``/``figure.height`` describe the whole figure, so the
        # per-cell size PairGrid wants is that size divided over the grid.
        figure_width, figure_height = self._figure_size(cfg=plot_cfg)
        cell_height = figure_height / max(n_params, 1)
        cell_width = figure_width / max(n_params, 1)

        grid = sns.PairGrid(
            data,
            height=cell_height,
            aspect=cell_width / cell_height,
            corner=False,
            despine=False,
        )

        # Every cell has its own units (a standard deviation, an ellipse extent,
        # a correlation), so the axes must not share limits: a shared axis would
        # let one cell's limits hide another cell's content.
        for ax in grid.axes.flat:
            _unshare_axes(ax)

        n_sigma = _cfg_get(plot_cfg, "n_sigma", default=1.0)
        cmap = plt.get_cmap(_cfg_get(plot_cfg, "cmap", default="coolwarm"))
        annotate = _cfg_get(plot_cfg, "annotation", default=True)
        decimal_places = _cfg_get(plot_cfg, "decimal_places", default=2)

        # The grid is laid out explicitly, and the colourbar gets its own axes.
        # ``constrained`` layout cannot do either job here: it gives up when a
        # colourbar shares the grid's axes on a small page ("axes sizes
        # collapsed to zero"), and the shared colourbar then takes its width
        # from the cells.  The margins are fixed in inches, so the cells - not
        # the labels - absorb a smaller page.
        grid_rect, colorbar_rect = _grid_layout(figure_width, figure_height)
        grid.figure.set_layout_engine("none")
        grid.figure.subplots_adjust(
            left=grid_rect[0],
            bottom=grid_rect[1],
            right=grid_rect[2],
            top=grid_rect[3],
            wspace=_GRID_WSPACE,
            hspace=_GRID_HSPACE,
        )
        # The cell size the annotations are fitted to is the one the layout
        # actually leaves, not the nominal ``figure_width / n_params``: the
        # margins and the inter-cell gaps both come out of the grid's width.
        grid_width = (grid_rect[2] - grid_rect[0]) * figure_width
        cell_width = grid_width / (n_params + (n_params - 1) * _GRID_WSPACE)

        grid.map_lower(
            functools.partial(
                _plot_covariance_ellipse,
                covariance=plot_covariance,
                index_of=index_of,
                n_sigma=n_sigma,
                cell_width_inches=cell_width,
            )
        )
        grid.map_upper(
            functools.partial(
                _plot_correlation_cell,
                correlations=correlations,
                index_of=index_of,
                cmap=cmap,
                annotate=annotate,
                decimal_places=decimal_places,
                cell_width_inches=cell_width,
            )
        )

        # The diagonal is drawn directly rather than through ``map_diag``:
        # seaborn maps the diagonal onto a hidden twin axis, which would leave
        # the visible cell empty and its ticks meaningless.
        for i in range(n_params):
            _plot_standard_deviation(
                grid.axes[i, i],
                standard_deviations[i],
                max_std,
                cell_width_inches=cell_width,
            )

        # Label only the outer edges, as a corner plot does, using the display
        # names rather than the internal grid keys.
        for i in range(n_params):
            for j in range(n_params):
                ax = grid.axes[i, j]
                ax.set_xlabel(parameter_names[j] if i == n_params - 1 else "")
                ax.set_ylabel(parameter_names[i] if j == 0 else "")

        # One colourbar for the whole upper triangle, so the correlation colours
        # are readable without a legend in every cell.  It gets its own axes:
        # ``ax=grid.axes`` would make the colourbar share the grid's space and
        # take its width from the cells.
        if n_params > 1:
            mappable = ScalarMappable(norm=Normalize(vmin=-1.0, vmax=1.0), cmap=cmap)
            mappable.set_array(np.array([]))
            colorbar_axes = grid.figure.add_axes(colorbar_rect)
            grid.figure.colorbar(mappable, cax=colorbar_axes, label="Correlation")

        # The default title is blank; a config that draws several of these
        # figures (one per model) sets ``suptitle`` to say which is which.
        _set_suptitle(
            grid.figure,
            _cfg_get(plot_cfg, "suptitle", default=""),
            fontsize=14,
        )
        return grid.figure, grid.axes


__all__ = ["CovarianceCorrelationPairGrid"]
