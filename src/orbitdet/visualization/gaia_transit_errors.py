"""Gaia random/systematic error components from the transit structure.

Gaia samples a source several times within one *transit* (the crossing of the
focal plane), and revisits it in later transits.  That structure splits the
residual scatter into two parts:

``random``
    The scatter *within* a transit, where the observing geometry is essentially
    fixed.  Estimating it as the pooled RMS of the residuals about each transit's
    own mean captures the per-crossing noise without contamination from slow
    (transit-to-transit) errors.

``systematic``
    The scatter *between* transits.  Each transit's mean is a low-noise estimate
    of that transit's systematic offset, so the spread of the transit means is the
    systematic error.

The two are computed in the Gaia scan frame (along-scan ``AL`` / across-scan
``AC``), which is where Gaia's errors are physically defined: ``AL`` is the
precise direction, ``AC`` is coarse.  Mixing the two into RA/Dec would average a
sub-mas axis with a ~mas axis and hide the structure.

The pure computation lives in :mod:`orbitdet.analysis.transit`, so the figure and
the table read the same numbers; this module re-exports it and adds the figure
that shows it (:class:`GaiaTransitErrorComponents`).
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.frames import analysis_frame
from orbitdet.analysis.transit import (
    DEFAULT_TRANSIT_GAP_SECONDS,
    TransitErrorComponents,
    compute_transit_error_components,
)
from orbitdet.visualization.base import (
    _make_hover_formatter,
    _set_suptitle,
    add_axes_legend,
    finalize_layout,
)
from orbitdet.visualization.residual_base import ResidualPlot, _cfg_get
from orbitdet.visualization.residuals import (
    _configure_datetime_axis,
    _rad_to_unit,
    _seconds_since_j2000_to_datetimes,
)

logger = logging.getLogger(__name__)


def _scan_frame_residuals(access: ObservationAccess, include_rejected: bool = False):
    """Return ``(epochs, al, ac)`` in the scan frame, read from the analysis frame.

    The scan-frame rotation is already applied by
    :func:`orbitdet.analysis.frames.analysis_frame`, so this only selects the
    rows that carry a finite scan angle and returns the rotated columns.  Returns
    ``None`` when no row has a scan angle (a non-scanning source).
    """
    frame = analysis_frame(access, unit=None, scan=True, normalized=False)
    al_col = "residual_along_scan_rad"
    ac_col = "residual_across_scan_rad"
    if "scan_angle" not in frame.columns or al_col not in frame.columns:
        logger.debug("No scan angles in the frame; skipping transit error components.")
        return None
    frame = frame.loc[frame["scan_angle"].notna()]
    if not include_rejected and "rejected" in frame.columns:
        frame = frame.loc[~frame["rejected"].astype(bool)]
    if frame.empty:
        return None
    epochs = frame["epoch_tdb"].to_numpy("float64")
    al = frame[al_col].to_numpy("float64")
    ac = frame[ac_col].to_numpy("float64")
    return epochs, al, ac


class GaiaTransitErrorComponents(ResidualPlot):
    """Plot the Gaia random/systematic error components of the scan-frame residuals.

    One panel per scan-frame component (along-scan ``AL``, across-scan ``AC``).
    Each panel shows the per-observation residuals (light) and the per-transit
    means (bold), so the within-transit scatter (random) and the spread of the
    transit means (systematic) are both visible; the two derived 1σ values are
    annotated in the panel.

    Only Gaia observations are meaningful here, and only rows with a scan angle
    contribute; other rows are skipped.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
        ``axes.unit``, ``include_rejected`` and ``transit_gap_seconds`` are read
        from here.
    access : ObservationAccess
        The access layer whose derived frame is plotted.
    """

    @property
    def transit_gap_seconds(self) -> float:
        """Epoch gap (seconds) above which a new transit starts, from the config."""
        return float(
            _cfg_get(
                self.cfg,
                "transit_gap_seconds",
                default=DEFAULT_TRANSIT_GAP_SECONDS,
            )
        )

    def components(self) -> TransitErrorComponents:
        """Compute the pooled transit error components across all scan rows."""
        gap = self.transit_gap_seconds

        at_scan = _scan_frame_residuals(self.access, self.include_rejected and self.plot_outliers)
        if at_scan is None:
            raise ValueError(
                "GaiaTransitErrorComponents: no observation with a scan angle and residuals "
                "was found."
            )
        epochs, al, ac = at_scan

        return compute_transit_error_components(epochs, al, ac, gap_seconds=gap)

    def _make_figure(self):
        plot_cfg = self.cfg
        fig_w, fig_h = self._figure_size()
        unit = _cfg_get(plot_cfg, "axes", "unit", default="mas")
        cmap = _cfg_get(plot_cfg, "styling", "cmap", default="tab10")
        colors = plt.get_cmap(cmap)
        marker_size = _cfg_get(plot_cfg, "styling", "marker_size", default=30)

        components = self.components()
        times = _seconds_since_j2000_to_datetimes(components.epochs)
        transit_times = _seconds_since_j2000_to_datetimes(components.transit_epoch)

        al_unit = _rad_to_unit(components.al, unit)
        ac_unit = _rad_to_unit(components.ac, unit)
        mean_al_unit = _rad_to_unit(components.transit_mean_al, unit)
        mean_ac_unit = _rad_to_unit(components.transit_mean_ac, unit)
        random_al_unit = float(_rad_to_unit(components.random_sigma_al, unit))
        random_ac_unit = float(_rad_to_unit(components.random_sigma_ac, unit))
        syst_al_unit = float(_rad_to_unit(components.systematic_sigma_al, unit))
        syst_ac_unit = float(_rad_to_unit(components.systematic_sigma_ac, unit))

        fig, axs = plt.subplots(1, 2, figsize=(fig_w, fig_h), sharex=False)
        panels = [
            (axs[0], "Along-scan", al_unit, mean_al_unit, random_al_unit, syst_al_unit),
            (axs[1], "Across-scan", ac_unit, mean_ac_unit, random_ac_unit, syst_ac_unit),
        ]
        for ax, title, values, means, sigma_random, sigma_syst in panels:
            ax.scatter(
                times,
                values,
                marker="o",
                s=marker_size * 0.5,
                color=colors(0),
                alpha=0.25,
                label="Observations",
            )
            ax.scatter(
                transit_times,
                means,
                marker="D",
                s=marker_size,
                color=colors(1),
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
                label="Transit means",
            )
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.set_title(title)
            ax.set_ylabel(f"Residual [{unit}]")
            ax.set_xlabel(_cfg_get(plot_cfg, "axes", "x_label", default="Epoch"))
            _configure_datetime_axis(ax)

            ax.annotate(
                f"random σ = {sigma_random:.3g} {unit}\n"
                f"systematic σ = {sigma_syst:.3g} {unit}\n"
                f"({components.transit_epoch.size} transits, "
                f"{components.epochs.size} obs)",
                xy=(0.02, 0.98),
                xycoords="axes fraction",
                ha="left",
                va="top",
                fontsize=9,
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
            )
            add_axes_legend(ax, plot_cfg, loc="upper right", fontsize=8)

            hover_x = _cfg_get(plot_cfg, "axes", "hover_x_label", default="Epoch")
            hover_y = _cfg_get(plot_cfg, "axes", "hover_y_label", default=f"Residual [{unit}]")
            ax.format_coord = _make_hover_formatter(hover_x, hover_y)

        suptitle = _cfg_get(
            plot_cfg,
            "titles",
            "suptitle",
            default="",
        )
        _set_suptitle(fig, suptitle)
        finalize_layout(fig)
        return fig, axs
