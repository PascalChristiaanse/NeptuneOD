"""The 1σ each weighting scheme assigned, one series per scheme.

The weighting-sensitivity study compares schemes through their fits, but the
quantity the fits inherit is the sigma each scheme chose for each observation.
This figure shows it directly: the assigned 1σ against epoch, with the
distribution of the same values beside it, one series per scheme.

The left column is the scheme's *resolution*.  A per-file scheme assigns one
sigma per observation file, so its points form horizontal bands one file wide; a
per-timeframe scheme assigns one per night, so its bands are one night wide.  The
right column is how the schemes' sigma distributions differ, which is what the
fits then inherit.

The sigma is the marginal ``sqrt(diag(W^-1))`` the access layer derives, not
``1 / sqrt(w)``: the two agree for diagonal weights and disagree by orders of
magnitude for a block-diagonal one, and the marginal value is the one the fit
used.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig

from orbitdet.visualization.base import _make_hover_formatter, _set_suptitle
from orbitdet.visualization.residual_base import ResidualPlot, _cfg_get
from orbitdet.visualization.residuals import (
    _configure_datetime_axis,
    _seconds_since_j2000_to_datetimes,
)

logger = logging.getLogger(__name__)

__all__ = ["AssignedSigmaComparison"]


def _log_bins(values: np.ndarray, n_bins: int) -> np.ndarray | None:
    """Return log-spaced bin edges spanning *values*, or ``None`` if degenerate.

    The sigmas span two orders of magnitude, so linear bins would put almost every
    observation in the first one.  The edges are shared by every scheme in a row,
    which is what makes the histograms comparable.
    """
    finite = values[np.isfinite(values) & (values > 0.0)]
    if finite.size < 2:
        return None
    low, high = float(finite.min()), float(finite.max())
    if not high > low:
        return None
    return np.geomspace(low, high, n_bins + 1)


class AssignedSigmaComparison(ResidualPlot):
    """Plot the 1σ each weighting scheme assigned, one series per scheme.

    The left column plots the assigned sigma against epoch, one row per component.
    The right column is the distribution of the same values, one outline per
    scheme, drawn horizontally so it shares the row's y axis with the scatter
    panel.  The bins are log-spaced and shared by every scheme in the row, and the
    height is the fraction of observations rather than a density: on log-spaced
    bins a density is per arcsecond, and the narrow low-sigma bins would tower
    over the rest.  The fraction axis is logarithmic too, so a scheme's sparse
    tail bins stay readable beside its peak.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block.  ``labels``, ``select``,
        ``include_rejected`` and the ``styling`` keys ``alpha``, ``n_bins`` and
        ``hist_linewidth`` are read here.
    accesses : sequence of ObservationAccess
        The access layers to overlay, in plotting order.  Each is built from one
        scheme's filtered collection, so it carries the weights that fit used.
    labels : sequence of str, optional
        Legend labels, one per access layer.  Defaults to ``Scheme 0``, ...
    """

    def __init__(self, cfg: DictConfig, accesses, labels=None):
        if not accesses:
            raise ValueError("accesses must be a non-empty sequence of ObservationAccess.")
        # The base class wants a single access layer; the first one supplies the
        # output name and the figure size.
        super().__init__(cfg, accesses[0])
        self.accesses = list(accesses)
        self.labels = (
            list(labels)
            if labels is not None
            else [f"Scheme {index}" for index in range(len(self.accesses))]
        )
        if len(self.labels) != len(self.accesses):
            raise ValueError(
                f"labels has {len(self.labels)} entries but "
                f"{len(self.accesses)} access layer(s) were given."
            )

    def _make_figure(self):
        plot_cfg = self.cfg
        fig_w, fig_h = self._figure_size()
        # The right column is the distribution of the left column's values, so the
        # two share the row's y axis; the rows are different components and keep
        # their own scales.
        fig, axs = plt.subplots(
            2,
            2,
            figsize=(fig_w, fig_h),
            sharey="row",
            width_ratios=(3, 1),
            layout="constrained",
        )

        colors, marker_size, _ = self._styling()
        alpha = float(_cfg_get(plot_cfg, "styling", "alpha", default=0.35))
        n_bins = int(_cfg_get(plot_cfg, "styling", "n_bins", default=60))
        hist_linewidth = float(_cfg_get(plot_cfg, "styling", "hist_linewidth", default=1.2))
        unit = str(_cfg_get(plot_cfg, "axes", "unit", default="arcsec"))

        frames = []
        for access in self.accesses:
            frame = self._frame_for(access, unit=unit, scan=False, normalized=False)
            frames.append(frame.sort_values("epoch_tdb", kind="stable"))

        peak = [0.0, 0.0]
        floor = [np.inf, np.inf]
        for row, column in enumerate((f"sigma_first_rad_{unit}", f"sigma_second_rad_{unit}")):
            if column not in frames[0].columns:
                raise ValueError(
                    f"Analysis frame has no '{column}' column; the collections carry "
                    f"no applied weights."
                )
            series = [frame[column].to_numpy("float64") for frame in frames]
            edges = _log_bins(np.concatenate(series), n_bins)

            for index, (frame, label, values) in enumerate(
                zip(frames, self.labels, series, strict=True)
            ):
                color = colors(index % colors.N)
                finite = np.isfinite(values) & (values > 0.0)
                epochs = _seconds_since_j2000_to_datetimes(
                    frame["epoch_tdb"].to_numpy("float64")[finite]
                )
                axs[row, 0].scatter(
                    epochs,
                    values[finite],
                    color=color,
                    alpha=alpha,
                    s=marker_size,
                    label=label,
                )

                if edges is None:
                    continue
                counts, _ = np.histogram(values[finite], bins=edges)
                fraction = counts / max(int(counts.sum()), 1)
                peak[row] = max(peak[row], float(fraction.max()))
                positive = fraction[fraction > 0.0]
                if positive.size:
                    floor[row] = min(floor[row], float(positive.min()))
                axs[row, 1].stairs(
                    fraction,
                    edges,
                    orientation="horizontal",
                    fill=False,
                    color=color,
                    linewidth=hist_linewidth,
                )

        for row in range(2):
            for ax in axs[row]:
                ax.set_yscale("log")
            # The right column shares the row's y axis, so its tick labels would
            # repeat the left column's.
            axs[row, 1].tick_params(labelleft=False)
            # The fraction axis is logarithmic so the sparse tail bins stay
            # readable beside the peak; a log axis cannot start at zero, so it
            # starts just below the smallest populated bin.
            if peak[row] > 0.0:
                axs[row, 1].set_xscale("log")
                axs[row, 1].set_xlim(floor[row] * 0.8, peak[row] * 1.05)

        axs[0, 0].set_title(_cfg_get(plot_cfg, "titles", "ra", default="Right Ascension"))
        axs[1, 0].set_title(_cfg_get(plot_cfg, "titles", "dec", default="Declination"))
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default="Assigned 1$\\sigma$ [arcsec]")
        axs[0, 0].set_ylabel(y_label)
        axs[1, 0].set_ylabel(y_label)
        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        axs[1, 0].set_xlabel(x_label)
        density_label = _cfg_get(
            plot_cfg, "axes", "density_label", default="Fraction of observations"
        )
        axs[1, 1].set_xlabel(density_label)
        # Both rows span the same epochs, so both get the same date formatter;
        # matplotlib's default differs between two axes with different tick counts.
        _configure_datetime_axis(axs[0, 0])
        _configure_datetime_axis(axs[1, 0])

        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default="Epoch")
        hover_y_label = _cfg_get(
            plot_cfg, "axes", "hover_y_label", default="Assigned 1$\\sigma$ [arcsec]"
        )
        fmt = _make_hover_formatter(hover_x_label, hover_y_label)
        axs[0, 0].format_coord = fmt
        axs[1, 0].format_coord = fmt

        self._figure_legend(fig, axs[0, 0])
        _set_suptitle(fig, self._suptitle(frames[0], "suptitle", ""))

        return fig, axs
