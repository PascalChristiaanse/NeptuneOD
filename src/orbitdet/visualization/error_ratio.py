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
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from orbitdet.visualization.base import _make_hover_formatter
from orbitdet.visualization.simulation_base import ArrayPlot, _cfg_get

__all__ = ["TrueToFormalErrorRatio"]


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


def _envelope(epochs: np.ndarray, series: list[np.ndarray], window_days: float):
    """Reduce each series to its min/max envelope over fixed time windows.

    Returns the window-centre epochs and, for each input series, two arrays of
    the same length: the window minimum and the window maximum.  NaN samples are
    ignored, so a window whose samples are all undefined yields NaN rather than
    a spurious zero.

    Parameters
    ----------
    epochs : np.ndarray
        Sample epochs in seconds since J2000, ascending.
    series : list[np.ndarray]
        The series to reduce, each the same length as ``epochs``.
    window_days : float
        Window width in days.

    Returns
    -------
    tuple
        ``(centres, lows, highs)`` where ``centres`` is in seconds since J2000
        and ``lows``/``highs`` are lists with one array per input series.
    """
    epochs = np.asarray(epochs, dtype=float)
    window_seconds = window_days * 86400.0
    # Bin index per sample, relative to the first epoch, so the windows tile the
    # arc without depending on an absolute calendar boundary.
    bins = np.floor((epochs - epochs[0]) / window_seconds).astype(int)
    unique_bins = np.unique(bins)

    centres = np.empty(unique_bins.size)
    lows = [np.full(unique_bins.size, np.nan) for _ in series]
    highs = [np.full(unique_bins.size, np.nan) for _ in series]

    for position, bin_index in enumerate(unique_bins):
        mask = bins == bin_index
        centres[position] = epochs[mask].mean()
        for output_low, output_high, values in zip(lows, highs, series):
            window = np.asarray(values, dtype=float)[mask]
            finite = window[np.isfinite(window)]
            if finite.size:
                output_low[position] = finite.min()
                output_high[position] = finite.max()

    return centres, lows, highs


class TrueToFormalErrorRatio(ArrayPlot):
    """True-to-formal error ratio of the fitted trajectory, per RSW component.

    Four panels, matching :class:`~orbitdet.visualization.RSWDistance`: the
    radial, along-track and cross-track ratios, plus the ratio of the position
    error norm to the quadrature sum of the three formal errors.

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
        rsw_components = np.asarray(self.rsw_components, dtype=float)
        rsw_sigma = np.asarray(self.rsw_sigma, dtype=float)

        if rsw_components.shape != rsw_sigma.shape:
            raise ValueError(
                f"rsw_components {rsw_components.shape} and rsw_sigma "
                f"{rsw_sigma.shape} must have the same shape."
            )
        if rsw_components.ndim != 2 or rsw_components.shape[1] < 3:
            raise ValueError(
                f"Expected an (N, >=3) array of RSW components, got {rsw_components.shape}."
            )

        times = _seconds_since_j2000_to_datetimes(epochs)

        absolute = bool(_cfg_get(plot_cfg, "styling", "absolute", default=False))
        log_scale = bool(_cfg_get(plot_cfg, "styling", "log_scale", default=False))
        if log_scale and not absolute:
            raise ValueError(
                "styling.log_scale requires styling.absolute: a signed ratio has "
                "no logarithm.  Set absolute: true to plot |true / formal|."
            )

        # The norm ratio compares the length of the error vector with the
        # quadrature sum of the three formal errors, which is the 1-sigma
        # uncertainty on that length.
        error_norm = np.linalg.norm(rsw_components[:, :3], axis=1)
        sigma_norm = np.sqrt(np.sum(rsw_sigma[:, :3] ** 2, axis=1))

        ratios = [
            _safe_ratio(rsw_components[:, 0], rsw_sigma[:, 0]),
            _safe_ratio(rsw_components[:, 1], rsw_sigma[:, 1]),
            _safe_ratio(rsw_components[:, 2], rsw_sigma[:, 2]),
            _safe_ratio(error_norm, sigma_norm),
        ]
        if absolute:
            ratios = [np.abs(ratio) for ratio in ratios]

        # The radial and cross-track ratios oscillate once per Triton orbit
        # (5.877 d).  Over a hundred-year arc that is ~6200 cycles, i.e. more
        # than ten per pixel, so a line plot of the raw ratio is a solid band no
        # matter how finely the archive is sampled.  Reducing each window to its
        # min/max envelope keeps the information a reader can actually use - how
        # large the ratio gets, and when - without the aliasing.
        envelope_days = _cfg_get(plot_cfg, "styling", "envelope_days", default=None)
        if envelope_days is not None:
            envelope_days = float(envelope_days)
            if envelope_days <= 0.0:
                raise ValueError(f"styling.envelope_days must be positive, got {envelope_days}.")
            envelope_epochs, lows, highs = _envelope(epochs, ratios, envelope_days)
            times = _seconds_since_j2000_to_datetimes(envelope_epochs)
            ratios = list(zip(lows, highs))

        fig_w, fig_h = self._figure_size()

        titles = {
            "r": _cfg_get(plot_cfg, "titles", "r", default="Radial (R)"),
            "s": _cfg_get(plot_cfg, "titles", "s", default="Transverse (S)"),
            "w": _cfg_get(plot_cfg, "titles", "w", default="Cross-track (W)"),
            "norm": _cfg_get(plot_cfg, "titles", "norm", default="L2 Norm of RSW"),
        }
        suptitle = _cfg_get(
            plot_cfg,
            "titles",
            "suptitle",
            default="True-to-Formal Error Ratio of the Fitted Trajectory",
        )

        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default="True / Formal Error")
        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default=x_label)
        hover_y_label = _cfg_get(plot_cfg, "axes", "hover_y_label", default=y_label)

        line_color = _cfg_get(plot_cfg, "styling", "line_color", default="black")
        line_width = float(_cfg_get(plot_cfg, "styling", "linewidth", default=0.8))
        reference_levels = _cfg_get(plot_cfg, "styling", "reference_levels", default=[1.0])
        reference_color = _cfg_get(plot_cfg, "styling", "reference_color", default="C3")
        reference_style = _cfg_get(plot_cfg, "styling", "reference_style", default="--")
        reference_alpha = float(_cfg_get(plot_cfg, "styling", "reference_alpha", default=0.7))

        fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h), sharex=True)
        axes = np.asarray(axes).reshape(-1)

        series = [
            (ratios[0], titles["r"]),
            (ratios[1], titles["s"]),
            (ratios[2], titles["w"]),
            (ratios[3], titles["norm"]),
        ]
        for index, (ax, (values, title)) in enumerate(zip(axes, series)):
            if envelope_days is None:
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
            for level in reference_levels:
                level = float(level)
                ax.axhline(
                    level,
                    color=reference_color,
                    linestyle=reference_style,
                    alpha=reference_alpha,
                    linewidth=line_width,
                )
                # A signed ratio is symmetric about zero, so the negative band
                # edge is drawn too; an absolute ratio has no negative side.
                if not absolute and level != 0.0:
                    ax.axhline(
                        -level,
                        color=reference_color,
                        linestyle=reference_style,
                        alpha=reference_alpha,
                        linewidth=line_width,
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

        fig.suptitle(suptitle, fontsize=14)
        fig.align_ylabels(axes)
        fig.set_tight_layout(True)

        return fig, axes
