"""Base class for plotter classes in the visualization module.

A plotter class encapsulates the construction of a matplotlib figure and the
bookkeeping every figure needs: saving it as a PDF to the Hydra output
directory and pickling the figure for interactive inspection.

Subclasses implement :meth:`Plot._make_figure`, which builds and returns the
``(fig, axes)`` tuple. The public :meth:`Plot.plot` method wraps that with the
bookkeeping above, so callers only need::

    fig, ax = Residuals(figure_cfg, access).plot()
"""

import functools
import pickle
import re
from abc import ABC, abstractmethod
from pathlib import Path

import matplotlib.dates as mdates
from hydra.core.hydra_config import HydraConfig
from matplotlib.layout_engine import PlaceHolderLayoutEngine, TightLayoutEngine
from omegaconf import DictConfig


def _snake_case(name: str) -> str:
    """Convert a CamelCase class name to snake_case (e.g. ``ResidualsPSD`` → ``residuals_psd``)."""
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _datetime_hover_formatter(x, y, hover_x_label: str, hover_y_label: str) -> str:
    """Format ``ax.format_coord`` coordinates with a datetime x axis.

    Module-level (not a closure) so the figure can be pickled by
    :meth:`Plot._save_figure_pickle`.
    """
    try:
        dt = mdates.num2date(x)
        xs = dt.isoformat(sep=" ")
    except Exception:
        xs = f"{x:.6g}"
    return f"{hover_x_label}: {xs}, {hover_y_label}: {y:.3e}"


def _plain_hover_formatter(x, y, hover_x_label: str, hover_y_label: str) -> str:
    """Format ``ax.format_coord`` coordinates with numeric x and y axes.

    Module-level (not a closure) so the figure can be pickled by
    :meth:`Plot._save_figure_pickle`.
    """
    return f"{hover_x_label}: {x:.3e}, {hover_y_label}: {y:.3e}"


def _make_hover_formatter(hover_x_label: str, hover_y_label: str, datetime_x: bool = True):
    """Return a *picklable* ``ax.format_coord`` callable.

    A nested-function closure cannot be pickled, which breaks the ``.fig``
    serialization in :meth:`Plot.publish`. Returning a
    :class:`functools.partial` over a module-level function keeps the formatter
    serializable while preserving the labels and formatting behavior.

    Parameters
    ----------
    hover_x_label, hover_y_label : str
        Labels shown in the interactive coordinate readout.
    datetime_x : bool, optional
        Whether the x coordinate is a Matplotlib date number that should be
        rendered as an ISO timestamp. Defaults to ``True``.
    """
    formatter = _datetime_hover_formatter if datetime_x else _plain_hover_formatter
    return functools.partial(formatter, hover_x_label=hover_x_label, hover_y_label=hover_y_label)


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


def _set_suptitle(fig, text, **kwargs):
    """Set the figure suptitle only when *text* is non-empty.

    Every plotter defaults its title to an empty string, so a figure without a
    configured title stays untitled.  Skipping the call (rather than passing an
    empty string) also keeps the layout engine from reserving a blank band
    above the axes.
    """
    if text:
        fig.suptitle(text, **kwargs)


#: Legend placements accepted by ``legend.position``.
#:
#: ``panel``
#:     Inside one of the axes, anchored to a corner (the historical default).
#: ``bottom``
#:     Below the axes, centred on the figure, outside the plotting area.
LEGEND_POSITIONS = ("panel", "bottom")

#: Placement used when a figure config names none.
DEFAULT_LEGEND_POSITION = "panel"


def legend_enabled(cfg) -> bool:
    """Return whether the figure should draw a legend at all.

    Configuration::

        legend:
          enabled: false

    Defaults to ``True``, so existing figures keep their legend.
    """
    return bool(_cfg_get(cfg, "legend", "enabled", default=True))


def legend_position(cfg, default: str = DEFAULT_LEGEND_POSITION) -> str:
    """Return the configured legend placement, ``"panel"`` or ``"bottom"``.

    Configuration::

        legend:
          position: "bottom"   # panel | bottom

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block.
    default : str, optional
        Placement used when the config names none.  Plotters that have always
        drawn their legend below the axes pass ``"bottom"`` so an unconfigured
        figure keeps its historical layout.

    Raises
    ------
    ValueError
        If the configured position is not recognised.
    """
    position = str(_cfg_get(cfg, "legend", "position", default=default))
    if position not in LEGEND_POSITIONS:
        known = ", ".join(LEGEND_POSITIONS)
        raise ValueError(f"Unknown legend position '{position}'. Known: {known}.")
    return position


def legend_ncols(cfg, default: int = 2) -> int:
    """Return the configured legend column count, falling back to *default*."""
    try:
        return int(_cfg_get(cfg, "legend", "ncols", default=default))
    except Exception:
        return default


def _legend_style(cfg) -> dict:
    """Return the keyword arguments shared by every legend this module draws."""
    return {
        "frameon": bool(_cfg_get(cfg, "legend", "frameon", default=True)),
        "framealpha": float(_cfg_get(cfg, "legend", "framealpha", default=0.6)),
        "fontsize": _cfg_get(cfg, "legend", "fontsize", default=None),
    }


def _fit_legend_width(fig, draw, max_ncols: int):
    """Draw a figure legend, reducing its columns until it fits the page width.

    Observatory names are long, so a three-column legend can be wider than the
    figure.  *draw* is called with a column count and must return the legend it
    created; the previous attempt is removed before the next one is drawn.

    Parameters
    ----------
    fig : plt.Figure
        The figure the legend belongs to.
    draw : callable
        ``draw(ncols) -> matplotlib.legend.Legend``.
    max_ncols : int
        Upper bound on the column count.

    Returns
    -------
    matplotlib.legend.Legend or None
        The legend that fits, or the last attempt when none does.
    """
    legend = None
    for ncols in range(max(1, max_ncols), 0, -1):
        if legend is not None:
            legend.remove()
        legend = draw(ncols)
        fig.canvas.draw()
        if legend.get_window_extent().width <= fig.bbox.width:
            break
    return legend


def add_figure_legend(fig, handles, labels, cfg, *, extra_kwargs=None) -> None:
    """Draw one legend for the whole figure, below the axes.

    Used when ``legend.position`` is ``"bottom"``: the legend is anchored
    outside the plotting area, centred on the figure, so it never covers the
    data.  A layout engine is required for that, because only an engine measures
    an ``outside`` legend and shrinks the axes to make room for it; a fixed
    ``bbox_to_anchor`` cannot, since the legend's height depends on the number
    of entries and columns.

    Parameters
    ----------
    fig : plt.Figure
        The figure to draw on.
    handles, labels : sequence
        The legend entries.
    cfg : DictConfig
        The figure's own configuration block.
    extra_kwargs : dict, optional
        Additional keyword arguments for :meth:`matplotlib.figure.Figure.legend`.
    """
    if not handles:
        return

    # An ``outside`` legend is only kept clear of the axes by a layout engine
    # that measures it.  A figure that already has one keeps it; otherwise
    # ``tight`` is installed, which reserves the room and - unlike
    # ``constrained`` - still works on a figure that already created a colorbar.
    if fig.get_layout_engine() is None:
        fig.set_layout_engine("tight")

    style = _legend_style(cfg)
    style.update(extra_kwargs or {})
    legend = _fit_legend_width(
        fig,
        lambda ncols: fig.legend(
            handles,
            labels,
            ncols=ncols,
            loc="outside lower center",
            **style,
        ),
        legend_ncols(cfg),
    )
    # Remember the legend so :func:`finalize_layout` can reserve its band.
    fig._outside_legend = legend


def add_figure_legend_groups(fig, groups, cfg, *, extra_kwargs=None) -> None:
    """Draw one figure legend per encoding channel, stacked below the axes.

    A figure that encodes two channels - colour for one column, marker shape for
    another - needs two legends, because one legend cannot say which channel a
    row belongs to.  Stacking them below the axes keeps both out of the data.

    ``groups`` is a sequence of ``(title, handles, labels)``, drawn bottom-up in
    the order given.  The first group is drawn as an ``outside`` legend so the
    layout engine reserves its band; the others are anchored above it and the
    reserved band is grown to cover them, because the engine only measures
    ``outside`` legends.

    Parameters
    ----------
    fig : plt.Figure
        The figure to draw on.
    groups : sequence of (str | None, sequence, sequence)
        One ``(title, handles, labels)`` entry per legend.  A group without
        handles is skipped, and a single remaining group is drawn exactly as
        :func:`add_figure_legend` would.
    cfg : DictConfig
        The figure's own configuration block.
    extra_kwargs : dict, optional
        Additional keyword arguments for :meth:`matplotlib.figure.Figure.legend`.
    """
    groups = [(title, list(handles), list(labels)) for title, handles, labels in groups if handles]
    if not groups:
        return

    if len(groups) == 1:
        title, handles, labels = groups[0]
        kwargs = dict(extra_kwargs or {})
        if title:
            kwargs["title"] = title
        add_figure_legend(fig, handles, labels, cfg, extra_kwargs=kwargs)
        return

    engine = fig.get_layout_engine()
    if engine is None:
        fig.set_layout_engine("constrained")
        engine = fig.get_layout_engine()

    style = _legend_style(cfg)
    style.update(extra_kwargs or {})
    ncols = legend_ncols(cfg)
    # Gap between two stacked legends, in figure fractions.
    pad = 0.01

    legends = []
    offset = 0.0
    for index, (title, handles, labels) in enumerate(groups):
        kwargs = dict(style)
        if title:
            kwargs["title"] = title
        if index == 0:
            legend = _fit_legend_width(
                fig,
                lambda cols: fig.legend(
                    handles, labels, ncols=cols, loc="outside lower center", **kwargs
                ),
                ncols,
            )
        else:
            legend = _fit_legend_width(
                fig,
                lambda cols: fig.legend(
                    handles,
                    labels,
                    ncols=cols,
                    loc="lower center",
                    bbox_to_anchor=(0.5, offset),
                    **kwargs,
                ),
                ncols,
            )
        fig.canvas.draw()
        offset += legend.get_window_extent().height / fig.bbox.height + pad
        legends.append(legend)

    # The engine already reserves the first (``outside``) legend's band, so the
    # rectangle only has to grow by the stacked legends above it.  A ``tight``
    # engine measures no ``outside`` legend at all, so it needs the whole band.
    #
    # The two engines read ``rect`` differently: ``constrained`` takes
    # ``(left, bottom, width, height)`` and ``tight`` takes
    # ``(left, bottom, right, top)``.  Passing the wrong shape silently pushes
    # the axes off the top of the page.
    first_height = legends[0].get_window_extent().height / fig.bbox.height
    if isinstance(engine, TightLayoutEngine):
        rect = (0.0, offset, 1.0, 1.0)
    else:
        rect = (0.0, offset - first_height, 1.0, 1.0 - (offset - first_height))
    engine.set(rect=rect)
    # Remember the band so :func:`finalize_layout` reserves the same room.
    fig._outside_legend = legends[-1]
    fig._outside_legend_band = offset


def finalize_layout(fig, *, rect=None, pad=0.02) -> None:
    """Resolve the figure layout, reserving a band for an outside legend.

    Plotters call this instead of ``fig.set_tight_layout(True)``.  Tight layout
    does not measure figure-level legends, so an ``outside`` legend drawn below
    the axes would be overlapped by the x-axis labels; the legend's measured
    height is therefore reserved at the bottom of the layout rectangle.

    A figure whose engine is ``constrained`` already accounts for an outside
    legend, so only the ``tight`` engine needs the explicit reservation.

    Parameters
    ----------
    fig : plt.Figure
        The figure to lay out.
    rect : tuple of float, optional
        ``(left, bottom, right, top)`` in figure fractions, as accepted by the
        layout engine.  The reserved legend band is merged into ``bottom``.
    pad : float, optional
        Extra figure fraction left between the legend and the axes.
    """
    engine = fig.get_layout_engine()
    if engine is None or isinstance(engine, PlaceHolderLayoutEngine):
        # ``JointGrid`` installs a placeholder engine, which cannot lay the
        # figure out at all; ``tight`` is the engine that can.
        fig.set_layout_engine("tight")
        engine = fig.get_layout_engine()

    legend = getattr(fig, "_outside_legend", None)
    if legend is not None and isinstance(engine, TightLayoutEngine):
        # The legend's height is only known once it has been drawn.
        fig.canvas.draw()
        band = legend.get_window_extent().height / fig.bbox.height + pad
        base = rect if rect is not None else (0.0, 0.0, 1.0, 1.0)
        rect = (base[0], max(base[1], band), base[2], base[3])

    if rect is not None:
        engine.set(rect=rect)


def add_axes_legend(
    ax,
    cfg,
    *,
    handles=None,
    labels=None,
    loc=None,
    default_position=DEFAULT_LEGEND_POSITION,
    **kwargs,
) -> None:
    """Draw a legend on *ax*, honouring ``legend.enabled`` and ``legend.position``.

    With ``legend.position: "bottom"`` the legend is moved off the axes and
    drawn once for the whole figure, centred below the plotting area.  With the
    default ``"panel"`` placement it stays inside the axes, anchored to the
    configured corner.

    Parameters
    ----------
    ax : plt.Axes
        The axes whose labelled artists supply the entries (and the axes the
        panel legend is drawn on).
    cfg : DictConfig
        The figure's own configuration block.
    handles, labels : sequence, optional
        Explicit entries.  Defaults to the axes' own labelled artists.
    loc : str, optional
        Matplotlib ``loc`` for the panel placement.  Defaults to the configured
        ``legend.loc``, then ``"best"``.
    default_position : str, optional
        Placement used when the config names none.
    **kwargs
        Additional keyword arguments for :meth:`matplotlib.axes.Axes.legend`.
    """
    if not legend_enabled(cfg):
        return

    if handles is None or labels is None:
        handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return

    if legend_position(cfg, default=default_position) == "bottom":
        # Plotters call this once per panel; the bottom placement is a single
        # figure legend, so only the first call draws it.
        if not ax.figure.legends:
            add_figure_legend(ax.figure, handles, labels, cfg)
        return

    style = _legend_style(cfg)
    style.update(kwargs)
    if loc is None:
        loc = str(_cfg_get(cfg, "legend", "loc", default="best"))
    style.setdefault("ncols", legend_ncols(cfg))
    ax.legend(handles, labels, loc=loc, **style)


#: A4 in inches (210 x 297 mm).
A4_WIDTH_INCHES = 8.27
A4_HEIGHT_INCHES = 11.69

#: Named portions of an A4 page, as ``(width, height)`` in inches.
#:
#: ``full``
#:     The whole page, portrait.
#: ``half_height``
#:     Full width, half the height — the usual shape for a figure that occupies
#:     the top or bottom half of a page.
#: ``half_width``
#:     Half the width, full height — a tall figure beside text.
#: ``quarter_corner``
#:     Half the width and half the height — a corner of the page.
PAPER_SIZES: dict[str, tuple[float, float]] = {
    "full": (A4_WIDTH_INCHES, A4_HEIGHT_INCHES),
    "half_height": (A4_WIDTH_INCHES, A4_HEIGHT_INCHES / 2),
    "half_width": (A4_WIDTH_INCHES / 2, A4_HEIGHT_INCHES),
    "quarter_corner": (A4_WIDTH_INCHES / 2, A4_HEIGHT_INCHES / 2),
    "quarter_square": (A4_WIDTH_INCHES / 2, A4_WIDTH_INCHES / 2),
}

#: Paper size used when a figure config names none.
DEFAULT_PAPER_SIZE = "half_height"


def paper_size_inches(name: str) -> tuple[float, float]:
    """Return the ``(width, height)`` in inches of a named A4 portion.

    Parameters
    ----------
    name : str
        One of the keys of :data:`PAPER_SIZES`.

    Returns
    -------
    tuple[float, float]
        The figure size in inches.

    Raises
    ------
    ValueError
        If *name* is not a known paper size.
    """
    try:
        return PAPER_SIZES[name]
    except KeyError:
        known = ", ".join(sorted(PAPER_SIZES))
        raise ValueError(f"Unknown paper size '{name}'. Known: {known}.") from None


class Plot(ABC):
    """Base class for all plotter classes.

    Parameters
    ----------
    cfg : DictConfig
        The Hydra experiment configuration.
    name : str, optional
        Base name used for output files. Defaults to the snake_case class name.
    """

    def __init__(self, cfg: DictConfig, name: str | None = None):
        self.cfg = cfg
        self.name = name or _snake_case(self.__class__.__name__)

    @abstractmethod
    def _make_figure(self):
        """Build and return the (fig, axes) tuple for this plot."""

    def _figure_size(self, panels: int = 1, cfg=None) -> tuple[float, float]:
        """Resolve the figure size in inches.

        Resolution order:

        1. ``figure.paper_size`` — a named A4 portion (see :data:`PAPER_SIZES`).
        2. ``figure.width`` / ``figure.height`` — explicit inches.
        3. :data:`DEFAULT_PAPER_SIZE` — half an A4 page.

        There is deliberately no per-plotter default: a figure that names no
        size gets the default paper size, so every figure in the thesis starts
        from the same page geometry.

        Parameters
        ----------
        panels : int, optional
            Number of vertically stacked panels.  The height is multiplied by
            this, so a six-panel figure is six half-pages tall rather than six
            panels squeezed into one.  Defaults to ``1``.
        cfg : DictConfig, optional
            The configuration block to read from.  Defaults to ``self.cfg``.
            Plotters whose config nests the figure block under a key (the
            validation plotters read ``cfg.integrator_convergence``) pass that
            sub-block here.

        Returns
        -------
        tuple[float, float]
            The figure size in inches.
        """
        cfg = self.cfg if cfg is None else cfg

        paper_size = _cfg_get(cfg, "figure", "paper_size", default=None)
        if paper_size is not None:
            width, height = paper_size_inches(str(paper_size))
            return width, height * panels

        width = _cfg_get(cfg, "figure", "width", default=None)
        height = _cfg_get(cfg, "figure", "height", default=None)
        if width is not None or height is not None:
            fallback_width, fallback_height = PAPER_SIZES[DEFAULT_PAPER_SIZE]
            return (
                float(width) if width is not None else fallback_width,
                (float(height) if height is not None else fallback_height) * panels,
            )

        width, height = PAPER_SIZES[DEFAULT_PAPER_SIZE]
        return width, height * panels

    def plot(self):
        """Build the figure, publish it, and return (fig, axes)."""
        fig, ax = self._make_figure()
        return self.publish(fig, ax)

    @staticmethod
    def _save_figure_pickle(fig, path: Path) -> None:
        """Serialize a Matplotlib Figure for later restoration."""
        with path.open("wb") as f:
            pickle.dump(fig, f, protocol=pickle.HIGHEST_PROTOCOL)

    def publish(self, fig, ax):
        """Save the figure as PDF and pickle it.

        Returns
        -------
        tuple
            The (fig, ax) tuple that was passed in.
        """
        output_dir = Path(HydraConfig.get().runtime.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save PDF for reports and publication.
        pdf_path = output_dir / f"{self.name}.pdf"
        fig.savefig(pdf_path)

        # Save the Matplotlib Figure for interactive inspection in VS Code.
        fig_path = output_dir / f"{self.name}.fig"
        self._save_figure_pickle(fig, fig_path)

        return fig, ax
