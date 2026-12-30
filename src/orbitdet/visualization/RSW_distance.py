import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from tudatpy.dynamics import propagation as prop
from tudatpy.dynamics import propagation_setup as prop_setup

from orbitdet.utility import dependent_variable_columns, history_to_array
from orbitdet.visualization.base import (
    _make_hover_formatter,
    _set_suptitle,
    add_figure_legend,
    finalize_layout,
    legend_enabled,
    legend_position,
)
from orbitdet.visualization.envelope import envelope_window_seconds, moving_window_extrema
from orbitdet.visualization.palettes import palette
from orbitdet.visualization.simulation_base import SimulationPlot, _cfg_get

#: Unix timestamp of J2000 (2000-01-01T12:00:00), used to convert a
#: ``DatetimeIndex`` back to seconds since J2000.
_J2000_UNIX_SECONDS = 946728000.0


def _seconds_since_j2000_to_datetimes(seconds_since_j2000):
    return pd.to_datetime(
        seconds_since_j2000,
        unit="s",
        origin=pd.Timestamp("2000-01-01T12:00:00"),
    )


def _datetimes_to_seconds_since_j2000(times) -> np.ndarray:
    """Convert a :class:`pandas.DatetimeIndex` back to seconds since J2000.

    ``DatetimeIndex.view("int64")`` yields counts in the index's own resolution,
    which is nanoseconds on older pandas and seconds on newer ones.  Casting to
    ``datetime64[s]`` first makes the conversion independent of that.
    """
    return (
        np.asarray(times.astype("datetime64[s]").view("int64"), dtype=float) - _J2000_UNIX_SECONDS
    )


def _configure_datetime_axis(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


#: Supported display units for the RSW components, as ``metres per unit``.
#:
#: The decomposition is always computed in metres (TudatPy's SI base unit); the
#: unit only affects what is drawn and labelled.
LENGTH_UNITS: dict[str, float] = {
    "m": 1.0,
    "km": 1e3,
}

#: Display unit used when a figure config names none.
DEFAULT_LENGTH_UNIT = "m"


def length_unit(plot_cfg) -> str:
    """Return the display unit named by ``axes.unit``, defaulting to metres.

    Parameters
    ----------
    plot_cfg : DictConfig
        The figure's own configuration block.

    Returns
    -------
    str
        One of the keys of :data:`LENGTH_UNITS`.

    Raises
    ------
    ValueError
        If the configured unit is not supported.
    """
    unit = str(_cfg_get(plot_cfg, "axes", "unit", default=DEFAULT_LENGTH_UNIT))
    if unit not in LENGTH_UNITS:
        known = ", ".join(sorted(LENGTH_UNITS))
        raise ValueError(f"Unknown length unit '{unit}'. Known: {known}.")
    return unit


def to_length_unit(values: np.ndarray, unit: str) -> np.ndarray:
    """Convert metres to the requested display unit."""
    return np.asarray(values) / LENGTH_UNITS[unit]


#: Colour collection used when a figure config names none.
#:
#: Black by default: the RSW panels are read as a set, and a single colour keeps
#: the eye on the shape of the curve rather than on the palette.  Set
#: ``styling.palette`` (or ``styling.colors``) in the figure config to override.
DEFAULT_COLORS: list[str] = ["black"]


def color_collection(plot_cfg) -> list[str]:
    """Return the line colours for this figure.

    Two ways to configure it, in precedence order::

        styling:
          palette: "okabe_ito"           # a named palette, cycled in order
          colors: ["#0072B2", "#D55E00"] # explicit colours, cycled in order

    ``palette`` is the preferred form: it keeps figures that should look alike
    consistent, and makes "is this colourblind-safe?" a question about one
    table.  ``colors`` remains for one-off overrides.

    A bare string is accepted for either key.

    Parameters
    ----------
    plot_cfg : DictConfig
        The figure's own configuration block.

    Returns
    -------
    list[str]
        The colours to cycle through, in order.

    Raises
    ------
    ValueError
        If the named palette is unknown, or ``colors`` is empty.
    """
    name = _cfg_get(plot_cfg, "styling", "palette", default=None)
    if name is not None:
        return palette(str(name))

    colors = _cfg_get(plot_cfg, "styling", "colors", default=None)
    if colors is None:
        return list(DEFAULT_COLORS)

    if isinstance(colors, str):
        colors = [colors]

    colors = [str(color) for color in colors]
    if not colors:
        raise ValueError("styling.colors must name at least one colour.")
    return colors


def color_for(colors: list[str], index: int) -> str:
    """Return the colour for series *index*, cycling through *colors*."""
    return colors[index % len(colors)]


#: Line styles used when a figure config names none.
#:
#: Solid by default, matching :data:`DEFAULT_COLORS`: a single series per panel
#: needs no second visual channel.  Set ``styling.linestyles`` to distinguish
#: series that would otherwise sit on top of each other.
DEFAULT_LINE_STYLES: list = ["-"]


def _to_linestyle(value):
    """Normalise one configured line style to something matplotlib accepts.

    A YAML list such as ``[0, [5, 1]]`` is a dash pattern, but matplotlib wants
    a tuple of tuples; an ``OmegaConf.ListConfig`` is not accepted at all.  A
    string (``"-"``, ``"--"``, ``":"``, ``"-."``) is passed through unchanged.
    """
    if isinstance(value, str):
        return value

    sequence = list(value)
    if len(sequence) == 2 and not isinstance(sequence[1], str):
        offset, dashes = sequence
        return (float(offset), tuple(float(step) for step in dashes))
    return tuple(float(step) for step in sequence)


def line_style_collection(plot_cfg) -> list:
    """Return the line styles for this figure.

    Configured positionally, cycled in order, exactly like
    :func:`color_collection`::

        styling:
          linestyles: ["-", "--", ":", "-."]

    A bare string is accepted for a single style.  Named styles (``"-"``,
    ``"--"``, ``":"``, ``"-."``) cover most figures; a dash pattern may be given
    as ``[offset, [on, off, ...]]`` when more than four styles are needed.

    Line style is the second visual channel, so it is what separates series that
    share a colour - or that overlap so closely that colour alone cannot tell
    them apart.

    Parameters
    ----------
    plot_cfg : DictConfig
        The figure's own configuration block.

    Returns
    -------
    list
        The line styles to cycle through, in order.

    Raises
    ------
    ValueError
        If ``styling.linestyles`` is empty.
    """
    styles = _cfg_get(plot_cfg, "styling", "linestyles", default=None)
    if styles is None:
        return list(DEFAULT_LINE_STYLES)

    if isinstance(styles, str):
        styles = [styles]

    styles = [_to_linestyle(style) for style in styles]
    if not styles:
        raise ValueError("styling.linestyles must name at least one style.")
    return styles


def line_style_for(styles: list, index: int):
    """Return the line style for series *index*, cycling through *styles*."""
    return styles[index % len(styles)]


#: Line width used when a figure config names none.
DEFAULT_LINEWIDTH = 1.5


def line_width_collection(plot_cfg) -> list[float]:
    """Return the line widths for this figure.

    Configured positionally and cycled in order, like
    :func:`color_collection` and :func:`line_style_collection`::

        styling:
          linewidths: [3.6, 0.9, 2.4]

    ``styling.linewidth`` (a single value) is still honoured as the fallback, so
    figures that predate per-series widths keep working.

    Width is the third visual channel, and the one that survives exact overlap:
    two curves that coincide to the pixel are indistinguishable by colour or
    dash pattern, but a thin line drawn over a thick one reads as a thin line
    inside a halo of the thicker colour.  See :func:`zorder_for_width` for the
    ordering that makes that work.

    Parameters
    ----------
    plot_cfg : DictConfig
        The figure's own configuration block.

    Returns
    -------
    list[float]
        The line widths to cycle through, in order.

    Raises
    ------
    ValueError
        If ``styling.linewidths`` is empty or names a non-positive width.
    """
    widths = _cfg_get(plot_cfg, "styling", "linewidths", default=None)
    if widths is None:
        single = _cfg_get(plot_cfg, "styling", "linewidth", default=DEFAULT_LINEWIDTH)
        return [float(single)]

    if isinstance(widths, (int, float)):
        widths = [widths]

    widths = [float(width) for width in widths]
    if not widths:
        raise ValueError("styling.linewidths must name at least one width.")
    if any(width <= 0.0 for width in widths):
        raise ValueError(f"styling.linewidths must be positive, got {widths}.")
    return widths


def line_width_for(widths: list[float], index: int) -> float:
    """Return the line width for series *index*, cycling through *widths*."""
    return widths[index % len(widths)]


def zorder_for_width(widths: list[float], index: int, base: float = 2.0) -> float:
    """Return a z-order that draws thicker lines *behind* thinner ones.

    Overlapping series are only distinguishable if the thinner line is on top:
    it then reads as a thin line inside a halo of the thicker colour.  Drawing
    the thick line last would bury the thin one completely.

    The order is derived from the resolved width rather than from the series
    index, so it stays correct when the width collection cycles and two series
    share a width - they then share a z-order and fall back to draw order.

    Parameters
    ----------
    widths : list[float]
        The width collection, as returned by :func:`line_width_collection`.
    index : int
        The series index.
    base : float, optional
        Z-order of the thickest line.  Matplotlib draws lines at ``2`` by
        default, above the grid, so that is the default here.

    Returns
    -------
    float
        The z-order for this series.
    """
    return base + (max(widths) - line_width_for(widths, index))


#: Panel names for the 2x2 RSW grid, in ``axes`` order.
#:
#: ``axes`` is flattened row-major, so index 0 is top-left, 1 top-right,
#: 2 bottom-left and 3 bottom-right.
PANEL_NAMES: dict[str, int] = {
    "top_left": 0,
    "top_right": 1,
    "bottom_left": 2,
    "bottom_right": 3,
}

#: Corner names accepted by ``legend.corner``, mapped to matplotlib's ``loc``.
LEGEND_CORNERS: dict[str, str] = {
    "top_left": "upper left",
    "top_right": "upper right",
    "bottom_left": "lower left",
    "bottom_right": "lower right",
}

#: Where the legend goes when a figure config names no placement.
DEFAULT_LEGEND_PANEL = "top_right"
DEFAULT_LEGEND_CORNER = "top_right"


def legend_placement(plot_cfg) -> tuple[int, str]:
    """Resolve where the figure legend should be drawn.

    The legend is placed *inside* one of the four panels rather than below the
    figure, so it cannot collide with the x-axis tick labels.

    Configuration::

        legend:
          panel: "top_right"     # top_left | top_right | bottom_left | bottom_right
          corner: "top_right"    # corner of that panel to anchor to

    Parameters
    ----------
    plot_cfg : DictConfig
        The figure's own configuration block.

    Returns
    -------
    tuple[int, str]
        ``(panel_index, matplotlib_loc)`` — the flattened axes index to draw the
        legend on, and the ``loc`` string for :meth:`matplotlib.axes.Axes.legend`.

    Raises
    ------
    ValueError
        If the configured panel or corner is not recognised.
    """
    panel = str(_cfg_get(plot_cfg, "legend", "panel", default=DEFAULT_LEGEND_PANEL))
    corner = str(_cfg_get(plot_cfg, "legend", "corner", default=DEFAULT_LEGEND_CORNER))

    if panel not in PANEL_NAMES:
        known = ", ".join(PANEL_NAMES)
        raise ValueError(f"Unknown legend panel '{panel}'. Known: {known}.")
    if corner not in LEGEND_CORNERS:
        known = ", ".join(LEGEND_CORNERS)
        raise ValueError(f"Unknown legend corner '{corner}'. Known: {known}.")

    return PANEL_NAMES[panel], LEGEND_CORNERS[corner]


#: Moving-window reductions accepted by ``styling.envelope_mode``.
#:
#: ``max``
#:     Draw only the window maximum.  This is the reduction a signed
#:     oscillation needs: the peak of each cycle survives, and the dense band
#:     that used to hide the other series collapses to one line.
#: ``minmax``
#:     Draw a filled band between the window minimum and maximum, plus both
#:     edges.  Use this when the lower excursion matters as much as the upper.
ENVELOPE_MODES: dict[str, str] = {
    "max": "upper envelope only",
    "minmax": "filled band between the window minimum and maximum",
}

#: Reduction used when ``styling.envelope_days`` is set but no mode is named.
DEFAULT_ENVELOPE_MODE = "max"


def envelope_mode(plot_cfg) -> str | None:
    """Resolve how a configured moving-window reduction is drawn.

    Returns ``None`` when ``styling.envelope_days`` is unset, which means every
    sample is plotted.

    Parameters
    ----------
    plot_cfg : DictConfig
        The figure's own configuration block.

    Returns
    -------
    str or None
        One of the keys of :data:`ENVELOPE_MODES`, or ``None``.

    Raises
    ------
    ValueError
        If the configured mode is not recognised.
    """
    if envelope_window_seconds(plot_cfg) is None:
        return None
    mode = str(_cfg_get(plot_cfg, "styling", "envelope_mode", default=DEFAULT_ENVELOPE_MODE))
    if mode not in ENVELOPE_MODES:
        known = ", ".join(ENVELOPE_MODES)
        raise ValueError(f"Unknown envelope mode '{mode}'. Known: {known}.")
    return mode


def envelope_series(plot_cfg, epochs, values):
    """Reduce one series to its moving-window extrema when the config asks for it.

    The reduction is what keeps a high-frequency oscillation from aliasing into
    a solid band that hides every other series in the panel.  It is applied per
    series, on that series' own epoch grid, so results with different cadences
    can still be overlaid.

    Parameters
    ----------
    plot_cfg : DictConfig
        The figure's own configuration block.
    epochs : np.ndarray
        Sample epochs in seconds since J2000, ascending.
    values : np.ndarray
        The series to reduce, the same length as ``epochs``.

    Returns
    -------
    tuple
        ``(epochs, low, high, mode)``.  ``mode`` is ``None`` when no window is
        configured, and ``low``/``high`` are then the original series (with
        ``low`` set to ``None``).  For ``mode == "max"`` only ``high`` is
        populated; for ``mode == "minmax"`` both edges are.
    """
    mode = envelope_mode(plot_cfg)
    values = np.asarray(values, dtype=float)
    if mode is None:
        return np.asarray(epochs, dtype=float), None, values, None

    window_seconds = envelope_window_seconds(plot_cfg)
    centres, lows, highs = moving_window_extrema(epochs, [values], window_seconds)
    low = None if mode == "max" else lows[0]
    return centres, low, highs[0], mode


def plot_envelope(
    ax,
    times,
    low,
    high,
    mode,
    *,
    color,
    linestyle=None,
    label=None,
    linewidth=None,
    alpha=None,
    band_alpha=0.25,
    zorder=None,
):
    """Draw one reduced series in the style its envelope mode implies.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel to draw on.
    times : array-like
        Window-centre epochs, already converted to matplotlib dates.
    low, high : np.ndarray or None
        The window edges.  ``low`` is ``None`` for ``mode == "max"``.
    mode : str or None
        The reduction mode returned by :func:`envelope_series`.  ``None`` draws
        a plain line through ``high``.
    color : str
        Line and band colour.
    linestyle : str or tuple, optional
        Line style, from :func:`line_style_collection`.  ``None`` leaves
        matplotlib's default.
    label : str, optional
        Legend label, applied to the upper line (not the band).
    linewidth, alpha : float, optional
        Line width and line alpha.
    band_alpha : float, optional
        Opacity of the filled band in ``minmax`` mode.  Defaults to ``0.25``.
    zorder : float, optional
        Draw order.  Use :func:`zorder_for_width` so a thin line sits on top of
        a thick one instead of being buried by it.  The band is drawn one step
        below its own edges.
    """
    if mode == "minmax":
        ax.fill_between(
            times,
            low,
            high,
            color=color,
            alpha=band_alpha,
            linewidth=0.0,
            zorder=None if zorder is None else zorder - 0.5,
        )
        ax.plot(
            times,
            low,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=alpha,
            zorder=zorder,
        )
        ax.plot(
            times,
            high,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=alpha,
            label=label,
            zorder=zorder,
        )
        return

    ax.plot(
        times,
        high,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        alpha=alpha,
        label=label,
        zorder=zorder,
    )


def add_panel_legend(axes, plot_cfg, n_entries: int) -> None:
    """Draw one legend for the grid, honouring the configured placement.

    By default the legend sits inside one of the panels, on a semi-transparent
    box, so the curves behind it stay partly visible instead of being hidden by
    an opaque patch.  ``legend.position: "bottom"`` moves it below the axes,
    centred on the figure, where it cannot cover the data.

    ``legend.enabled: false`` draws no legend at all.

    Parameters
    ----------
    axes : array-like
        The flattened axes of the 2x2 grid.
    plot_cfg : DictConfig
        The figure's own configuration block.
    n_entries : int
        Number of legend entries, used to pick a sensible column count.
    """
    if not legend_enabled(plot_cfg):
        return

    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        return

    if legend_position(plot_cfg) == "bottom":
        add_figure_legend(axes[0].figure, handles, labels, plot_cfg)
        return

    panel_index, loc = legend_placement(plot_cfg)

    # Keep the legend compact: one column for a couple of series, two beyond.
    ncols = int(_cfg_get(plot_cfg, "legend", "ncols", default=1 if n_entries <= 3 else 2))

    axes[panel_index].legend(
        handles,
        labels,
        loc=loc,
        ncols=ncols,
        frameon=bool(_cfg_get(plot_cfg, "legend", "frameon", default=True)),
        framealpha=float(_cfg_get(plot_cfg, "legend", "framealpha", default=0.6)),
        fontsize=_cfg_get(plot_cfg, "legend", "fontsize", default=None),
    )


def compute_rsw_components(
    sim_results: prop.SimulationResults,
    position_dependent_variable: (
        prop_setup.dependent_variable.SingleDependentVariableSaveSettings
    ),
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Decompose a relative-position dependent variable into RSW components.

    Shared by :class:`RSWDistance` and :class:`RSWDistanceComparison` so the
    decomposition is written once.  The RSW frame is built from the propagated
    body's inertial state at each epoch.

    Parameters
    ----------
    sim_results : prop.SimulationResults
        The propagation result carrying both the state history and the
        dependent-variable history.
    position_dependent_variable : SingleDependentVariableSaveSettings
        The relative-position dependent variable to decompose.

    Returns
    -------
    tuple
        ``(times, rsw_components, rsw_norm)`` where ``times`` is a
        :class:`pandas.DatetimeIndex`, ``rsw_components`` has shape
        ``(n_epochs, 3)`` and ``rsw_norm`` has shape ``(n_epochs,)``.

    Notes
    -----
    The decomposition is fully vectorised.  Building the per-epoch
    ``{epoch: array}`` dictionary that
    :func:`~orbitdet.utility.create_dependent_variable_dictionary` returns costs
    seconds per result on a densely sampled arc (hundreds of thousands of
    epochs), and the per-epoch loop over it costs as much again.  The saved
    histories are already flat arrays, so they are read once with
    :func:`~orbitdet.utility.dependent_variable_columns` and
    :func:`~orbitdet.utility.history_to_array` instead.
    """
    dependent_variable_epochs, relative_position = dependent_variable_columns(
        sim_results, position_dependent_variable
    )
    state_epochs, state_values = history_to_array(sim_results.state_history)

    n_epochs = relative_position.shape[0]
    if state_values.shape[0] != n_epochs:
        raise ValueError(
            f"Mismatch between state history ({state_values.shape[0]} entries) and "
            f"dependent variable history ({n_epochs} entries)."
        )
    # The two histories are read as parallel arrays, so their epochs must line
    # up row for row.  Indexing by epoch key (as the per-epoch loop did) made
    # this implicit; checking it keeps a misaligned result from silently
    # producing a wrong frame.
    if not np.array_equal(state_epochs, dependent_variable_epochs):
        raise ValueError(
            "State history and dependent variable history do not share the same epochs."
        )

    times = _seconds_since_j2000_to_datetimes(dependent_variable_epochs)

    position = state_values[:, :3]
    velocity = state_values[:, 3:6]

    # RSW basis: R along the radius, W along the orbit normal, S completes the
    # right-handed set.  This is the same basis
    # ``frame_conversion.inertial_to_rsw_rotation_matrix`` builds per epoch.
    radius_norm = np.linalg.norm(position, axis=1)
    cross = np.cross(position, velocity)
    cross_norm = np.linalg.norm(cross, axis=1)

    # A degenerate state (position parallel to velocity) has no RSW frame.
    degenerate = cross_norm == 0.0
    skipped_epochs = int(degenerate.sum())
    if skipped_epochs > 0:
        warnings.warn(
            f"Skipped {skipped_epochs} / {n_epochs} epoch(s) where "
            f"position and velocity are parallel (cannot form RSW frame)."
        )

    with np.errstate(invalid="ignore", divide="ignore"):
        radial = position / radius_norm[:, None]
        cross_track = cross / cross_norm[:, None]
        transverse = np.cross(cross_track, radial)

        rsw_components = np.column_stack(
            [
                np.einsum("ij,ij->i", radial, relative_position),
                np.einsum("ij,ij->i", transverse, relative_position),
                np.einsum("ij,ij->i", cross_track, relative_position),
            ]
        )

    rsw_components[degenerate, :] = np.nan
    rsw_norm = np.linalg.norm(rsw_components, axis=1)
    return times, rsw_components, rsw_norm


def _resample_rsw(decomposed, target_epochs: np.ndarray):
    """Resample an RSW decomposition onto *target_epochs*.

    The components are interpolated linearly in time.  This is only used to put
    results with different integration cadences on a common grid for
    differencing; the underlying trajectories are sampled far more densely than
    the RSW components vary, so linear interpolation is adequate.

    Parameters
    ----------
    decomposed : tuple
        ``(times, rsw_components, rsw_norm)`` as returned by
        :func:`compute_rsw_components`.
    target_epochs : np.ndarray
        Epochs [s since J2000] to resample onto.

    Returns
    -------
    tuple
        ``(times, rsw_components, rsw_norm)`` on the target grid.
    """
    times, components, norm = decomposed
    # ``times`` is a DatetimeIndex; convert to seconds since J2000 to match the
    # target grid.
    source_epochs = _datetimes_to_seconds_since_j2000(times)

    if len(source_epochs) == len(target_epochs) and np.allclose(
        source_epochs, target_epochs, rtol=0.0, atol=1e-6
    ):
        return decomposed

    resampled = np.column_stack(
        [
            np.interp(target_epochs, source_epochs, components[:, column])
            for column in range(components.shape[1])
        ]
    )
    resampled_norm = np.linalg.norm(resampled, axis=1)
    return _seconds_since_j2000_to_datetimes(target_epochs), resampled, resampled_norm


class RSWDistance(SimulationPlot):
    """Decompose the relative position vector between two bodies into its Radial (R),
    Transverse (S), and Cross-track (W) components in the RSW frame.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
        ``central_body`` is read from here (default ``"Neptune"``).
    result : prop.SimulationResults
        The propagation result to plot.
    position_dependent_variable : SingleDependentVariableSaveSettings
        The relative-position dependent variable to decompose.
    """

    def __init__(
        self,
        cfg: DictConfig,
        result: prop.SimulationResults,
        position_dependent_variable: (
            prop_setup.dependent_variable.SingleDependentVariableSaveSettings
        ),
    ):
        super().__init__(cfg, result)
        self.position_dependent_variable = position_dependent_variable

    def _make_figure(self):
        plot_cfg = self.cfg
        position_dependent_variable = self.position_dependent_variable
        central_body = _cfg_get(plot_cfg, "central_body", default="Neptune")

        times, rsw_components, rsw_norm = compute_rsw_components(
            self.result, position_dependent_variable
        )

        fig_w, fig_h = self._figure_size()

        titles = {
            "r": _cfg_get(plot_cfg, "titles", "r", default="Radial (R)"),
            "s": _cfg_get(plot_cfg, "titles", "s", default="Transverse (S)"),
            "w": _cfg_get(plot_cfg, "titles", "w", default="Cross-track (W)"),
            "norm": _cfg_get(plot_cfg, "titles", "norm", default="L2 Norm of RSW"),
        }
        suptitle = _cfg_get(plot_cfg, "titles", "suptitle", default="")
        central = _cfg_get(plot_cfg, "central_body", default=central_body)
        try:
            if isinstance(suptitle, str):
                suptitle = suptitle.format(
                    body1=position_dependent_variable.associated_body,
                    body2=position_dependent_variable.secondary_body,
                    central_body=central,
                )
        except Exception:
            pass

        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        unit = length_unit(plot_cfg)
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default=f"Distance [{unit}]")
        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default=x_label)
        hover_y_label = _cfg_get(plot_cfg, "axes", "hover_y_label", default=y_label)

        fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h), sharex=True)
        axes = np.asarray(axes).reshape(-1)

        colors = color_collection(plot_cfg)
        linestyles = line_style_collection(plot_cfg)
        linewidths = line_width_collection(plot_cfg)
        series = [
            (to_length_unit(rsw_components[:, 0], unit), titles["r"]),
            (to_length_unit(rsw_components[:, 1], unit), titles["s"]),
            (to_length_unit(rsw_components[:, 2], unit), titles["w"]),
            (to_length_unit(rsw_norm, unit), titles["norm"]),
        ]
        # The moving-window reduction is applied per series, on the series' own
        # epoch grid, so a high-frequency oscillation collapses to its envelope
        # instead of aliasing into a band that hides the other panels' curves.
        band_alpha = float(_cfg_get(plot_cfg, "styling", "envelope_alpha", default=0.25))
        epoch_seconds = _datetimes_to_seconds_since_j2000(times)
        for index, (ax, (values, title)) in enumerate(zip(axes, series)):
            centres, low, high, mode = envelope_series(plot_cfg, epoch_seconds, values)
            plot_envelope(
                ax,
                _seconds_since_j2000_to_datetimes(centres),
                low,
                high,
                mode,
                color=color_for(colors, index),
                linestyle=line_style_for(linestyles, index),
                linewidth=line_width_for(linewidths, index),
                zorder=zorder_for_width(linewidths, index),
                band_alpha=band_alpha,
            )
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            ax.format_coord = _make_hover_formatter(hover_x_label, hover_y_label)

        for ax in axes[::2]:
            ax.set_ylabel(y_label)

        for ax in axes[2:]:
            _configure_datetime_axis(ax)
            ax.set_xlabel(x_label)

        _set_suptitle(
            fig,
            suptitle,
            fontsize=14,
        )
        fig.align_ylabels(axes)
        finalize_layout(fig)

        return fig, axes


class RSWDistanceComparison(SimulationPlot):
    """Overlay the RSW decomposition of several propagation results.

    Each result is one line per panel, labelled by its entry in
    ``labels``.  This is how two dynamical variants (e.g. two Neptune pole
    models) are compared on a single figure without a second plotter.

    A component that oscillates many times per pixel - the cross-track
    separation oscillates once per Triton orbit, ~9300 times over a 150-year
    arc - aliases into a solid band that hides every other series.  Set
    ``styling.envelope_days`` to reduce each series to its moving-window
    extrema before drawing it; see :func:`envelope_series`.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
        ``central_body`` is read from here (default ``"Neptune"``).
        ``styling.envelope_days`` (days, default unset) enables the
        moving-window reduction; ``styling.envelope_mode`` selects ``"max"``
        (upper edge only, the default) or ``"minmax"`` (filled band);
        ``styling.envelope_alpha`` sets the band opacity.
    results : list[prop.SimulationResults]
        The propagation results to overlay, in plotting order.
    position_dependent_variable : SingleDependentVariableSaveSettings
        The relative-position dependent variable to decompose.  It must be
        present in every result, which is why the sweep runs the same config
        with only a value override.
    labels : list[str] | None
        Legend labels, one per result.  Defaults to ``Result 0``, ``Result 1``,
        ...
    """

    def __init__(
        self,
        cfg: DictConfig,
        results: list[prop.SimulationResults],
        position_dependent_variable: (
            prop_setup.dependent_variable.SingleDependentVariableSaveSettings
        ),
        labels: list[str] | None = None,
    ):
        if not results:
            raise ValueError("results must be a non-empty list of SimulationResults.")
        # The base class wants a single result; the first one supplies the
        # output name and the figure size.
        super().__init__(cfg, results[0])
        self.results = results
        self.position_dependent_variable = position_dependent_variable
        self.labels = labels or [f"Result {i}" for i in range(len(results))]

        if len(self.labels) != len(self.results):
            raise ValueError(
                f"labels has {len(self.labels)} entries but {len(self.results)} "
                "result(s) were given."
            )

    def _make_figure(self):
        plot_cfg = self.cfg
        position_dependent_variable = self.position_dependent_variable
        central_body = _cfg_get(plot_cfg, "central_body", default="Neptune")

        # Decompose every result once, up front.
        decomposed = [
            compute_rsw_components(result, position_dependent_variable) for result in self.results
        ]

        fig_w, fig_h = self._figure_size()

        titles = {
            "r": _cfg_get(plot_cfg, "titles", "r", default="Radial (R)"),
            "s": _cfg_get(plot_cfg, "titles", "s", default="Transverse (S)"),
            "w": _cfg_get(plot_cfg, "titles", "w", default="Cross-track (W)"),
            "norm": _cfg_get(plot_cfg, "titles", "norm", default="L2 Norm of RSW"),
        }
        suptitle = _cfg_get(plot_cfg, "titles", "suptitle", default="")
        central = _cfg_get(plot_cfg, "central_body", default=central_body)
        try:
            if isinstance(suptitle, str):
                suptitle = suptitle.format(
                    body1=position_dependent_variable.associated_body,
                    body2=position_dependent_variable.secondary_body,
                    central_body=central,
                )
        except Exception:
            pass

        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        unit = length_unit(plot_cfg)
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default=f"Distance [{unit}]")
        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default=x_label)
        hover_y_label = _cfg_get(plot_cfg, "axes", "hover_y_label", default=y_label)

        fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h), sharex=True)
        axes = np.asarray(axes).reshape(-1)

        colors = color_collection(plot_cfg)
        linestyles = line_style_collection(plot_cfg)
        linewidths = line_width_collection(plot_cfg)

        # Overlaid series often sit on top of each other, so the line style is
        # configurable: a lower alpha and a thinner line let every series show
        # through.  ``styling.alpha`` and ``styling.linewidths`` set them.
        alpha = float(_cfg_get(plot_cfg, "styling", "alpha", default=1.0))

        # Panel index -> (component column, title).  ``None`` selects the norm.
        panels = [
            (0, titles["r"]),
            (1, titles["s"]),
            (2, titles["w"]),
            (None, titles["norm"]),
        ]

        # Each result keeps its own epoch grid, so the reduction is applied per
        # series rather than on a shared grid.
        band_alpha = float(_cfg_get(plot_cfg, "styling", "envelope_alpha", default=0.25))
        series_epochs = [_datetimes_to_seconds_since_j2000(times) for times, _, _ in decomposed]

        for ax, (column, title) in zip(axes, panels):
            for index, ((_, components, norm), label) in enumerate(zip(decomposed, self.labels)):
                values = norm if column is None else components[:, column]
                centres, low, high, mode = envelope_series(
                    plot_cfg, series_epochs[index], to_length_unit(values, unit)
                )
                plot_envelope(
                    ax,
                    _seconds_since_j2000_to_datetimes(centres),
                    low,
                    high,
                    mode,
                    color=color_for(colors, index),
                    linestyle=line_style_for(linestyles, index),
                    label=label,
                    linewidth=line_width_for(linewidths, index),
                    alpha=alpha,
                    band_alpha=band_alpha,
                    zorder=zorder_for_width(linewidths, index),
                )
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            ax.format_coord = _make_hover_formatter(hover_x_label, hover_y_label)

        for ax in axes[::2]:
            ax.set_ylabel(y_label)

        for ax in axes[2:]:
            _configure_datetime_axis(ax)
            ax.set_xlabel(x_label)

        # One legend for the whole figure, drawn inside a panel so it cannot
        # collide with the x-axis tick labels.
        add_panel_legend(axes, plot_cfg, len(self.labels))

        _set_suptitle(fig, suptitle, fontsize=14)
        fig.align_ylabels(axes)
        finalize_layout(fig)

        return fig, axes


class RSWDistanceDifference(SimulationPlot):
    """Plot the RSW difference between a reference result and comparison results.

    Where :class:`RSWDistanceComparison` overlays the absolute RSW components,
    this plots ``reference - comparison`` for each comparison result.  That is
    the figure that answers "how much do two dynamical variants disagree?",
    which the absolute overlay cannot show when the curves sit on top of each
    other.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
        ``central_body`` is read from here (default ``"Neptune"``).
        config keys:
            - ``central_body``: the central body for the RSW frame
              (default ``"Neptune"``)
            - ``titles``: a mapping of panel names to titles (default
              ``"Radial (R)"``, ``"Transverse (S)"``, ``"Cross-track (W)"``,
              ``"L2 Norm of RSW"``)
            - ``axes``: a mapping of axis labels (default ``"Epoch"``,
              ``"Difference [unit]"``)
            - ``styling``: a mapping of styling options (default
              ``palette: "okabe_ito"``, ``colors: ["#0072B2", "#D55E00"]``)
            - ``legend``: a mapping of legend options (default
              ``panel: "top_right"``, ``corner: "top_right"``, ``ncols: 1``)
            - ``figure_size``: a mapping of figure size options (default
              ``width: 10``, ``height: 8``)
            - ``output``: a mapping of output options (default
              ``filename: "rsw_difference.pdf"``, ``dpi: 300``)
            - ``savefig``: a mapping of savefig options (default
              ``bbox_inches: "tight"``, ``pad_inches: 0.1``)
            - ``show``: a boolean indicating whether to show the figure
              (default ``False``)
            - ``close``: a boolean indicating whether to close the figure
              after saving (default ``True``)
    reference_result : prop.SimulationResults
        The result every comparison is subtracted from.
    comparison_results : list[prop.SimulationResults]
        The results to subtract from the reference, in plotting order.
    position_dependent_variable : SingleDependentVariableSaveSettings
        The relative-position dependent variable to decompose.  It must be
        present in every result.
    labels : list[str] | None
        Legend labels, one per comparison result.  Defaults to
        ``Comparison 0``, ``Comparison 1``, ...
    """

    def __init__(
        self,
        cfg: DictConfig,
        reference_result: prop.SimulationResults,
        comparison_results: list[prop.SimulationResults],
        position_dependent_variable: (
            prop_setup.dependent_variable.SingleDependentVariableSaveSettings
        ),
        labels: list[str] | None = None,
    ):
        if not comparison_results:
            raise ValueError("comparison_results must be a non-empty list of SimulationResults.")
        super().__init__(cfg, reference_result)
        self.reference_result = reference_result
        self.comparison_results = comparison_results
        self.position_dependent_variable = position_dependent_variable
        self.labels = labels or [f"Comparison {i}" for i in range(len(comparison_results))]

        if len(self.labels) != len(self.comparison_results):
            raise ValueError(
                f"labels has {len(self.labels)} entries but "
                f"{len(self.comparison_results)} comparison result(s) were given."
            )

    def _make_figure(self):
        plot_cfg = self.cfg
        position_dependent_variable = self.position_dependent_variable
        central_body = _cfg_get(plot_cfg, "central_body", default="Neptune")

        ref_times, ref_components, ref_norm = compute_rsw_components(
            self.reference_result, position_dependent_variable
        )

        # Decompose every comparison once, up front, then resample each onto the
        # reference epoch grid.  The results need not share a cadence: the
        # integrator differs per dynamics model, so a comparison can have far
        # more epochs than the reference.  Subtracting them element-wise would
        # only work if the grids matched.
        ref_epochs, _ = history_to_array(self.reference_result.dependent_variable_history)
        decomposed = [
            _resample_rsw(
                compute_rsw_components(result, position_dependent_variable),
                ref_epochs,
            )
            for result in self.comparison_results
        ]

        fig_w, fig_h = self._figure_size()

        titles = {
            "r": _cfg_get(plot_cfg, "titles", "r", default="Radial (R)"),
            "s": _cfg_get(plot_cfg, "titles", "s", default="Transverse (S)"),
            "w": _cfg_get(plot_cfg, "titles", "w", default="Cross-track (W)"),
            "norm": _cfg_get(plot_cfg, "titles", "norm", default="L2 Norm of RSW"),
        }
        suptitle = _cfg_get(plot_cfg, "titles", "suptitle", default="")
        central = _cfg_get(plot_cfg, "central_body", default=central_body)
        try:
            if isinstance(suptitle, str):
                suptitle = suptitle.format(
                    body1=position_dependent_variable.associated_body,
                    body2=position_dependent_variable.secondary_body,
                    central_body=central,
                )
        except Exception:
            pass

        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        unit = length_unit(plot_cfg)
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default=f"Difference [{unit}]")
        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default=x_label)
        hover_y_label = _cfg_get(plot_cfg, "axes", "hover_y_label", default=y_label)

        fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h), sharex=True)
        axes = np.asarray(axes).reshape(-1)

        colors = color_collection(plot_cfg)
        linestyles = line_style_collection(plot_cfg)
        linewidths = line_width_collection(plot_cfg)

        # Panel index -> (component column, title).  ``None`` selects the norm.
        panels = [
            (0, titles["r"]),
            (1, titles["s"]),
            (2, titles["w"]),
            (None, titles["norm"]),
        ]

        # The comparisons were resampled onto the reference grid, so every
        # series shares one epoch vector.
        band_alpha = float(_cfg_get(plot_cfg, "styling", "envelope_alpha", default=0.25))
        series_epochs = [_datetimes_to_seconds_since_j2000(times) for times, _, _ in decomposed]

        for ax, (column, title) in zip(axes, panels):
            for index, ((_, components, norm), label) in enumerate(zip(decomposed, self.labels)):
                if column is None:
                    values = ref_norm - norm
                else:
                    values = ref_components[:, column] - components[:, column]
                centres, low, high, mode = envelope_series(
                    plot_cfg, series_epochs[index], to_length_unit(values, unit)
                )
                plot_envelope(
                    ax,
                    _seconds_since_j2000_to_datetimes(centres),
                    low,
                    high,
                    mode,
                    color=color_for(colors, index),
                    linestyle=line_style_for(linestyles, index),
                    label=label,
                    linewidth=line_width_for(linewidths, index),
                    band_alpha=band_alpha,
                    zorder=zorder_for_width(linewidths, index),
                )
            # The zero reference sits below every series, so a thick line
            # cannot be mistaken for the axis.
            ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5, zorder=1.5)
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            ax.format_coord = _make_hover_formatter(hover_x_label, hover_y_label)

        # Set only on the left panels
        for ax in axes[::2]:
            ax.set_ylabel(y_label)

        for ax in axes[2:]:
            _configure_datetime_axis(ax)
            ax.set_xlabel(x_label)

        # One legend for the whole figure, drawn inside a panel so it cannot
        # collide with the x-axis tick labels.
        add_panel_legend(axes, plot_cfg, len(self.labels))

        _set_suptitle(fig, suptitle, fontsize=14)
        fig.align_ylabels(axes)
        finalize_layout(fig)

        return fig, axes
