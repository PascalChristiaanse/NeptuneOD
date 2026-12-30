"""True-to-formal error ratio of the fitted trajectory, over time.

The *true* error is the fitted trajectory minus the reference ephemeris; the
*formal* error is the 1-sigma uncertainty the covariance propagation predicts.
Their ratio answers the question a formal error alone cannot: is the solution
actually as good as it claims to be?  A ratio near one means the covariance
describes the real error; a ratio well above one means the fit is worse than its
own uncertainty budget says.

Both inputs come from the archive ``scripts/propagate_covariance.py`` writes:

``rsw_components``
    The fitted trajectory minus the reference ephemeris, in the RSW frame.  This
    is the true error.
``rsw_sigma``
    The 1-sigma position formal errors in the same frame.

Because both are already in RSW and on the same epoch grid, the ratio is a
straight division - no interpolation and no frame rotation is needed here.

:class:`TrueToFormalErrorRatio` draws one fit; :class:`TrueToFormalErrorRatioComparison`
overlays several, which is how a sensitivity study compares the schemes' agreement
with their own uncertainty budgets on one figure.
"""

from __future__ import annotations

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
from orbitdet.visualization.envelope import envelope_window_seconds, moving_window_extrema
from orbitdet.visualization.RSW_distance import (
    color_collection,
    color_for,
    envelope_series,
    line_style_collection,
    line_style_for,
    line_width_collection,
    line_width_for,
    plot_envelope,
    zorder_for_width,
)
from orbitdet.visualization.simulation_base import ArrayPlot, _cfg_get

__all__ = ["TrueToFormalErrorRatio", "TrueToFormalErrorRatioComparison"]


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


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide, returning NaN where the denominator is zero or non-finite.

    A formal error of exactly zero means the covariance carries no information
    in that direction, so the ratio is undefined rather than infinite; NaN keeps
    the curve from spiking to the top of the axes and hiding everything else.
    """
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    ratio = np.full(numerator.shape, np.nan)
    usable = np.isfinite(denominator) & (denominator > 0.0) & np.isfinite(numerator)
    ratio[usable] = numerator[usable] / denominator[usable]
    return ratio


def _rsw_ratios(
    rsw_components: np.ndarray,
    rsw_sigma: np.ndarray,
    *,
    absolute: bool,
) -> list[np.ndarray]:
    """Return the R, S and W true-to-formal ratios of one fit.

    Parameters
    ----------
    rsw_components : np.ndarray
        Shape ``(N, >=3)`` fitted-minus-reference position difference in RSW,
        in metres.
    rsw_sigma : np.ndarray
        Shape ``(N, >=3)`` 1-sigma formal errors in RSW, in metres.
    absolute : bool
        Return ``|ratio|`` instead of the signed ratio.

    Returns
    -------
    list[np.ndarray]
        Three arrays, in panel order: R, S, W.
    """
    rsw_components = np.asarray(rsw_components, dtype=float)
    rsw_sigma = np.asarray(rsw_sigma, dtype=float)

    if rsw_components.shape != rsw_sigma.shape:
        raise ValueError(
            f"rsw_components {rsw_components.shape} and rsw_sigma "
            f"{rsw_sigma.shape} must have the same shape."
        )
    if rsw_components.ndim != 2 or rsw_components.shape[1] < 3:
        raise ValueError(
            f"Expected an (N, >=3) array of RSW components, got {rsw_components.shape}."
        )

    ratios = [
        _safe_ratio(rsw_components[:, 0], rsw_sigma[:, 0]),
        _safe_ratio(rsw_components[:, 1], rsw_sigma[:, 1]),
        _safe_ratio(rsw_components[:, 2], rsw_sigma[:, 2]),
    ]
    if absolute:
        ratios = [np.abs(ratio) for ratio in ratios]
    return ratios


def _ratio_titles(plot_cfg) -> dict[str, str]:
    """Return the three panel titles named by the figure config."""
    return {
        "r": _cfg_get(plot_cfg, "titles", "r", default="Radial (R)"),
        "s": _cfg_get(plot_cfg, "titles", "s", default="Transverse (S)"),
        "w": _cfg_get(plot_cfg, "titles", "w", default="Cross-track (W)"),
    }


def _draw_reference_levels(ax, plot_cfg, *, absolute: bool, line_width: float) -> None:
    """Draw the configured horizontal reference lines on one panel.

    A signed ratio is symmetric about zero, so the negative band edge is drawn
    too; an absolute ratio has no negative side.
    """
    reference_levels = _cfg_get(plot_cfg, "styling", "reference_levels", default=[1.0])
    reference_color = _cfg_get(plot_cfg, "styling", "reference_color", default="C3")
    reference_style = _cfg_get(plot_cfg, "styling", "reference_style", default="--")
    reference_alpha = float(_cfg_get(plot_cfg, "styling", "reference_alpha", default=0.7))

    for level in reference_levels:
        level = float(level)
        ax.axhline(
            level,
            color=reference_color,
            linestyle=reference_style,
            alpha=reference_alpha,
            linewidth=line_width,
        )
        if not absolute and level != 0.0:
            ax.axhline(
                -level,
                color=reference_color,
                linestyle=reference_style,
                alpha=reference_alpha,
                linewidth=line_width,
            )


class TrueToFormalErrorRatio(ArrayPlot):
    """True-to-formal error ratio of the fitted trajectory, per RSW component.

    Three vertically stacked panels, matching
    :class:`~orbitdet.visualization.PropagatedFormalErrorsRSW`: the radial,
    along-track and cross-track ratios.

    The ratio is signed by default, so a curve that stays inside the
    :math:`\\pm 1` reference band is a solution whose error is within its own
    1-sigma uncertainty, and the sign says which side of the reference
    ephemeris it falls on.  Set ``styling.absolute: true`` to plot the magnitude
    instead, which is easier to read when the sign flips often.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
    epochs : np.ndarray
        Epochs in seconds since J2000.
    rsw_components : np.ndarray
        Shape ``(N, 3)`` array of the fitted-minus-reference position
        difference in the RSW frame, in metres.  This is the true error.
    rsw_sigma : np.ndarray
        Shape ``(N, 3)`` array of the 1-sigma formal errors in RSW, in metres.
    """

    def __init__(
        self,
        cfg,
        epochs: np.ndarray,
        rsw_components: np.ndarray,
        rsw_sigma: np.ndarray,
    ):
        super().__init__(cfg, epochs)
        self.rsw_components = rsw_components
        self.rsw_sigma = rsw_sigma

    def _make_figure(self):
        plot_cfg = self.cfg
        epochs = self.epochs

        times = _seconds_since_j2000_to_datetimes(epochs)

        absolute = bool(_cfg_get(plot_cfg, "styling", "absolute", default=False))
        log_scale = bool(_cfg_get(plot_cfg, "styling", "log_scale", default=False))
        if log_scale and not absolute:
            raise ValueError(
                "styling.log_scale requires styling.absolute: a signed ratio has "
                "no logarithm.  Set absolute: true to plot |true / formal|."
            )

        ratios = _rsw_ratios(self.rsw_components, self.rsw_sigma, absolute=absolute)

        # The radial and cross-track ratios oscillate once per Triton orbit
        # (5.877 d).  Over a hundred-year arc that is ~6200 cycles, i.e. more
        # than ten per pixel, so a line plot of the raw ratio is a solid band no
        # matter how finely the archive is sampled.  Reducing each window to its
        # min/max envelope keeps the information a reader can actually use - how
        # large the ratio gets, and when - without the aliasing.
        envelope_seconds = envelope_window_seconds(plot_cfg)
        if envelope_seconds is not None:
            envelope_epochs, lows, highs = moving_window_extrema(epochs, ratios, envelope_seconds)
            times = _seconds_since_j2000_to_datetimes(envelope_epochs)
            ratios = list(zip(lows, highs))

        fig_w, fig_h = self._figure_size()

        titles = _ratio_titles(plot_cfg)
        suptitle = _cfg_get(
            plot_cfg,
            "titles",
            "suptitle",
            default="",
        )

        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default="True / Formal Error")
        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default=x_label)
        hover_y_label = _cfg_get(plot_cfg, "axes", "hover_y_label", default=y_label)

        line_color = _cfg_get(plot_cfg, "styling", "line_color", default="black")
        line_width = float(_cfg_get(plot_cfg, "styling", "linewidth", default=0.8))

        fig, axes = plt.subplots(3, 1, figsize=(fig_w, fig_h), sharex=True)
        axes = np.asarray(axes).reshape(-1)

        series = [
            (ratios[0], titles["r"]),
            (ratios[1], titles["s"]),
            (ratios[2], titles["w"]),
        ]
        for ax, (values, title) in zip(axes, series):
            if envelope_seconds is None:
                ax.plot(times, values, color=line_color, linewidth=line_width)
            else:
                # ``ratios`` was replaced by the (low, high) pair per window.
                low, high = values
                if absolute:
                    # The lower edge of |ratio| is just how close the signed
                    # ratio came to zero inside the window, which is arbitrary
                    # and reads as noise.  The upper edge is the quantity of
                    # interest: how large the ratio gets.
                    ax.plot(times, high, color=line_color, linewidth=line_width)
                else:
                    ax.fill_between(
                        times,
                        low,
                        high,
                        color=line_color,
                        alpha=float(_cfg_get(plot_cfg, "styling", "envelope_alpha", default=0.35)),
                        linewidth=0.0,
                    )
                    ax.plot(times, low, color=line_color, linewidth=line_width)
                    ax.plot(times, high, color=line_color, linewidth=line_width)
            _draw_reference_levels(ax, plot_cfg, absolute=absolute, line_width=line_width)
            ax.set_title(title)
            ax.set_ylabel(y_label)
            if log_scale:
                ax.set_yscale("log")
            ax.grid(True, alpha=0.3)
            ax.format_coord = _make_hover_formatter(hover_x_label, hover_y_label)

        for ax in axes[2:]:
            _configure_datetime_axis(ax)
            ax.set_xlabel(x_label)

        _set_suptitle(fig, suptitle, fontsize=14)
        fig.align_ylabels(axes)
        finalize_layout(fig)

        return fig, axes


class TrueToFormalErrorRatioComparison(ArrayPlot):
    """Overlay the true-to-formal error ratio of several fits.

    The multi-result counterpart of :class:`TrueToFormalErrorRatio`: the same
    three vertically stacked panels (R, S, W), but each panel carries one curve
    per fit instead of a single curve.  That is how the weighting-sensitivity
    study shows whether the choice of weighting scheme changes how well the
    solution matches its own uncertainty budget, which the per-scheme figures
    cannot show side by side.

    Each fit keeps its own epoch grid, so the envelope reduction is applied per
    series rather than on a shared grid.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
    epochs : list[np.ndarray]
        One array of epochs in seconds since J2000 per fit, in plotting order.
    rsw_components : list[np.ndarray]
        One ``(N, >=3)`` array of the fitted-minus-reference position difference
        in the RSW frame, in metres, per fit.  This is the true error.
    rsw_sigma : list[np.ndarray]
        One ``(N, >=3)`` array of the 1-sigma formal errors in RSW, in metres,
        per fit.
    labels : list[str] | None
        Legend labels, one per fit.  Defaults to ``Result 0``, ``Result 1``, ...
    """

    def __init__(
        self,
        cfg,
        epochs: list[np.ndarray],
        rsw_components: list[np.ndarray],
        rsw_sigma: list[np.ndarray],
        labels: list[str] | None = None,
    ):
        epochs = list(epochs)
        rsw_components = list(rsw_components)
        rsw_sigma = list(rsw_sigma)
        if not epochs:
            raise ValueError("epochs must be a non-empty list of epoch arrays.")
        if not len(epochs) == len(rsw_components) == len(rsw_sigma):
            raise ValueError(
                f"epochs has {len(epochs)} entries, rsw_components has "
                f"{len(rsw_components)} and rsw_sigma has {len(rsw_sigma)}; one of "
                "each is needed per fit."
            )

        # The base class wants a single epoch array; the first one supplies the
        # figure size and the output name.
        super().__init__(cfg, epochs[0])
        self.epochs = epochs
        self.rsw_components = rsw_components
        self.rsw_sigma = rsw_sigma
        self.labels = labels or [f"Result {i}" for i in range(len(epochs))]

        if len(self.labels) != len(self.epochs):
            raise ValueError(
                f"labels has {len(self.labels)} entries but {len(self.epochs)} "
                "fit(s) were given."
            )

    def _make_figure(self):
        plot_cfg = self.cfg

        absolute = bool(_cfg_get(plot_cfg, "styling", "absolute", default=False))
        log_scale = bool(_cfg_get(plot_cfg, "styling", "log_scale", default=False))
        if log_scale and not absolute:
            raise ValueError(
                "styling.log_scale requires styling.absolute: a signed ratio has "
                "no logarithm.  Set absolute: true to plot |true / formal|."
            )

        # One ratio set per fit, each on that fit's own epoch grid.
        ratios = [
            _rsw_ratios(components, sigma, absolute=absolute)
            for components, sigma in zip(self.rsw_components, self.rsw_sigma)
        ]

        fig_w, fig_h = self._figure_size()

        titles = _ratio_titles(plot_cfg)
        suptitle = _cfg_get(plot_cfg, "titles", "suptitle", default="")

        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default="True / Formal Error")
        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default=x_label)
        hover_y_label = _cfg_get(plot_cfg, "axes", "hover_y_label", default=y_label)

        colors = color_collection(plot_cfg)
        linestyles = line_style_collection(plot_cfg)
        linewidths = line_width_collection(plot_cfg)
        alpha = float(_cfg_get(plot_cfg, "styling", "alpha", default=1.0))
        band_alpha = float(_cfg_get(plot_cfg, "styling", "envelope_alpha", default=0.25))

        fig, axes = plt.subplots(3, 1, figsize=(fig_w, fig_h), sharex=True)
        axes = np.asarray(axes).reshape(-1)

        panels = [
            (0, titles["r"]),
            (1, titles["s"]),
            (2, titles["w"]),
        ]
        for ax, (column, title) in zip(axes, panels):
            for index, (fit_epochs, fit_ratios) in enumerate(zip(self.epochs, ratios)):
                centres, low, high, mode = envelope_series(
                    plot_cfg, fit_epochs, fit_ratios[column]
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
            _draw_reference_levels(
                ax,
                plot_cfg,
                absolute=absolute,
                line_width=line_width_for(linewidths, 0),
            )
            ax.set_title(title)
            ax.set_ylabel(y_label)
            if log_scale:
                ax.set_yscale("log")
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
