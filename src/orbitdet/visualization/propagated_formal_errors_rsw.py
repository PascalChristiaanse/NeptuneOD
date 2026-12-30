import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from orbitdet.visualization.base import (
    _make_hover_formatter,
    _set_suptitle,
    add_axes_legend,
    finalize_layout,
)
from orbitdet.visualization.RSW_distance import (
    color_collection,
    color_for,
    envelope_series,
    length_unit,
    line_style_collection,
    line_style_for,
    line_width_collection,
    line_width_for,
    plot_envelope,
    to_length_unit,
    zorder_for_width,
)
from orbitdet.visualization.simulation_base import ArrayPlot, _cfg_get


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


class PropagatedFormalErrorsRSW(ArrayPlot):
    """Plot propagated formal errors in the RSW frame (Radial / Along-track / Cross-track).

    Three vertically stacked panels, one per RSW component, sharing the epoch
    axis.  Each panel carries its own title, so the component is identified
    without a legend.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
    epochs : np.ndarray
        Epochs in seconds since J2000.
    formal_errors_rsw : np.ndarray
        Shape ``(N, >=3)`` array of formal errors in RSW frame, in metres;
        columns 0, 1, 2 = Radial, Along-track, Cross-track.  ``axes.unit``
        selects the display unit (``"m"`` or ``"km"``); the array itself is
        always metres.
    observation_windows : list[tuple[float, float]], optional
        List of ``(start_epoch, end_epoch)`` pairs in seconds since J2000,
        marking observation windows with vertical dashed lines.
    """

    def __init__(
        self,
        cfg,
        epochs: np.ndarray,
        formal_errors_rsw: np.ndarray,
        observation_windows: list[tuple[float, float]] | None = None,
    ):
        super().__init__(cfg, epochs)
        self.formal_errors_rsw = formal_errors_rsw
        self.observation_windows = observation_windows

    def _make_figure(self):
        plot_cfg = self.cfg
        epochs = self.epochs
        formal_errors_rsw = self.formal_errors_rsw
        observation_windows = self.observation_windows

        fig_w, fig_h = self._figure_size()

        times = _seconds_since_j2000_to_datetimes(epochs)

        # The archive stores metres (TudatPy's SI base unit); ``axes.unit`` only
        # affects what is drawn and labelled, matching RSWDistance.
        unit = length_unit(plot_cfg)
        errors = to_length_unit(formal_errors_rsw, unit)

        titles = {
            "r": _cfg_get(plot_cfg, "titles", "r", default="Radial (R)"),
            "s": _cfg_get(plot_cfg, "titles", "s", default="Transverse (S)"),
            "w": _cfg_get(plot_cfg, "titles", "w", default="Cross-track (W)"),
        }
        suptitle = _cfg_get(plot_cfg, "titles", "suptitle", default="")

        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default=f"Formal Error [{unit}]")
        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default=x_label)
        hover_y_label = _cfg_get(plot_cfg, "axes", "hover_y_label", default=y_label)

        fig, axes = plt.subplots(3, 1, figsize=(fig_w, fig_h), sharex=True)
        axes = np.asarray(axes).reshape(-1)

        series = [
            (errors[:, 0], titles["r"]),
            (errors[:, 1], titles["s"]),
            (errors[:, 2], titles["w"]),
        ]
        for ax, (values, title) in zip(axes, series):
            ax.plot(times, values, alpha=0.8)
            if observation_windows is not None:
                for win_start, win_end in observation_windows:
                    dt_start = _seconds_since_j2000_to_datetimes(np.asarray([win_start]))[0]
                    dt_end = _seconds_since_j2000_to_datetimes(np.asarray([win_end]))[0]
                    ax.axvline(dt_start, color="b", linestyle="--", alpha=0.5)
                    ax.axvline(dt_end, color="b", linestyle="--", alpha=0.5)
            ax.set_title(title)
            ax.set_ylabel(y_label)
            ax.grid(True, alpha=0.3)
            ax.format_coord = _make_hover_formatter(hover_x_label, hover_y_label)

        for ax in axes[2:]:
            _configure_datetime_axis(ax)
            ax.set_xlabel(x_label)

        _set_suptitle(fig, suptitle, fontsize=14)
        fig.align_ylabels(axes)
        finalize_layout(fig)

        return fig, axes


class PropagatedFormalErrorsRSWComparison(ArrayPlot):
    """Overlay the propagated formal errors of several fits in the RSW frame.

    The multi-result counterpart of :class:`PropagatedFormalErrorsRSW`: the same
    three vertically stacked panels, one per RSW component, but each panel
    carries one curve per fit instead of a single curve.  That is how the
    weighting-sensitivity study shows whether the choice of weighting scheme
    changes the formal errors, which the per-scheme figures cannot show side by
    side.

    Each fit keeps its own epoch grid, so the curves are drawn per series rather
    than interpolated onto a shared grid.  ``styling.envelope_days`` reduces each
    series to its moving-window extrema on that grid before drawing it; see
    :func:`~orbitdet.visualization.RSW_distance.envelope_series`.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
    epochs : list[np.ndarray]
        One array of epochs in seconds since J2000 per fit, in plotting order.
    formal_errors_rsw : list[np.ndarray]
        One ``(N, >=3)`` array of formal errors in the RSW frame, in metres, per
        fit.  Columns 0, 1, 2 = Radial, Along-track, Cross-track.  ``axes.unit``
        selects the display unit (``"m"`` or ``"km"``); the arrays themselves are
        always metres.
    labels : list[str] | None
        Legend labels, one per fit.  Defaults to ``Result 0``, ``Result 1``, ...
    observation_windows : list[tuple[float, float]], optional
        List of ``(start_epoch, end_epoch)`` pairs in seconds since J2000,
        marking observation windows with vertical dashed lines.
    """

    def __init__(
        self,
        cfg,
        epochs: list[np.ndarray],
        formal_errors_rsw: list[np.ndarray],
        labels: list[str] | None = None,
        observation_windows: list[tuple[float, float]] | None = None,
    ):
        epochs = list(epochs)
        formal_errors_rsw = list(formal_errors_rsw)
        if not epochs:
            raise ValueError("epochs must be a non-empty list of epoch arrays.")
        if len(epochs) != len(formal_errors_rsw):
            raise ValueError(
                f"epochs has {len(epochs)} entries but formal_errors_rsw has "
                f"{len(formal_errors_rsw)}; one of each is needed per fit."
            )

        # The base class wants a single epoch array; the first one supplies the
        # figure size and the output name.
        super().__init__(cfg, epochs[0])
        self.epochs = epochs
        self.formal_errors_rsw = formal_errors_rsw
        self.labels = labels or [f"Result {i}" for i in range(len(epochs))]
        self.observation_windows = observation_windows

        if len(self.labels) != len(self.epochs):
            raise ValueError(
                f"labels has {len(self.labels)} entries but {len(self.epochs)} "
                "fit(s) were given."
            )

    def _make_figure(self):
        plot_cfg = self.cfg
        observation_windows = self.observation_windows

        fig_w, fig_h = self._figure_size()

        # The archive stores metres (TudatPy's SI base unit); ``axes.unit`` only
        # affects what is drawn and labelled, matching RSWDistance.
        unit = length_unit(plot_cfg)
        errors = [to_length_unit(values, unit) for values in self.formal_errors_rsw]

        titles = {
            "r": _cfg_get(plot_cfg, "titles", "r", default="Radial (R)"),
            "s": _cfg_get(plot_cfg, "titles", "s", default="Transverse (S)"),
            "w": _cfg_get(plot_cfg, "titles", "w", default="Cross-track (W)"),
        }
        suptitle = _cfg_get(plot_cfg, "titles", "suptitle", default="")

        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default=f"Formal Error [{unit}]")
        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default=x_label)
        hover_y_label = _cfg_get(plot_cfg, "axes", "hover_y_label", default=y_label)

        fig, axes = plt.subplots(3, 1, figsize=(fig_w, fig_h), sharex=True)
        axes = np.asarray(axes).reshape(-1)

        colors = color_collection(plot_cfg)
        linestyles = line_style_collection(plot_cfg)
        linewidths = line_width_collection(plot_cfg)

        # Overlaid curves often sit on top of each other, so the line style is
        # configurable: a lower alpha and a thinner line let every series show
        # through.  ``styling.alpha`` and ``styling.linewidths`` set them.
        alpha = float(_cfg_get(plot_cfg, "styling", "alpha", default=1.0))
        band_alpha = float(_cfg_get(plot_cfg, "styling", "envelope_alpha", default=0.25))

        panels = [
            (0, titles["r"]),
            (1, titles["s"]),
            (2, titles["w"]),
        ]
        for ax, (column, title) in zip(axes, panels):
            for index, series_errors in enumerate(errors):
                # The radial and cross-track formal errors oscillate once per
                # Triton orbit (5.877 d), which is far more than one cycle per
                # pixel over this arc, so the raw line aliases into a solid band
                # that hides the other schemes.  ``styling.envelope_days``
                # reduces each series to its moving-window extrema first; unset,
                # it draws every sample.
                centres, low, high, mode = envelope_series(
                    plot_cfg, self.epochs[index], series_errors[:, column]
                )
                plot_envelope(
                    ax,
                    _seconds_since_j2000_to_datetimes(centres),
                    low,
                    high,
                    mode,
                    color=color_for(colors, index),
                    linestyle=line_style_for(linestyles, index),
                    label=self.labels[index],
                    linewidth=line_width_for(linewidths, index),
                    alpha=alpha,
                    band_alpha=band_alpha,
                    zorder=zorder_for_width(linewidths, index),
                )
            if observation_windows is not None:
                for win_start, win_end in observation_windows:
                    dt_start = _seconds_since_j2000_to_datetimes(np.asarray([win_start]))[0]
                    dt_end = _seconds_since_j2000_to_datetimes(np.asarray([win_end]))[0]
                    ax.axvline(dt_start, color="b", linestyle="--", alpha=0.5)
                    ax.axvline(dt_end, color="b", linestyle="--", alpha=0.5)
            ax.set_title(title)
            ax.set_ylabel(y_label)
            ax.grid(True, alpha=0.3)
            ax.format_coord = _make_hover_formatter(hover_x_label, hover_y_label)

        for ax in axes[2:]:
            _configure_datetime_axis(ax)
            ax.set_xlabel(x_label)

        # One legend for the whole figure: the three panels share the same
        # series, so a per-panel legend would repeat it three times.
        add_axes_legend(axes[0], plot_cfg)

        _set_suptitle(fig, suptitle, fontsize=14)
        fig.align_ylabels(axes)
        finalize_layout(fig)

        return fig, axes
