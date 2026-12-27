"""Diagnostics for structure in the Gaia residuals.

The Gaia residuals are far larger than the archive's formal errors predict, and
the question this module answers is whether that excess is *systematic* - a
signal with a shape - or just an understated error budget.  Each figure isolates
one kind of shape:

``TransitMeanAutocorrelation``
    Does a transit's offset predict the next transit's?  A white series has no
    memory; a correlated one does, and the lag at which the correlation dies says
    how fast the error decorrelates.
``TransitMeanSemivariogram``
    How does the scatter between transits grow with their separation?  Unlike the
    autocorrelation this does not assume a stationary mean, so a drift shows up as
    a rising semivariance rather than being subtracted away.
``TransitMeanSineScan``
    How much amplitude sits at each physically motivated period - the target's
    rotation, Gaia's spin and precession, the annual and synodic cycles?  A
    periodogram says "some period near here"; this says "this period, and this
    much".
``TransitMeanPeriodogram``
    The untargeted search: which periods are present at all, and is the highest
    peak consistent with noise?
``TransitMeanMagnitudeCorrelation``
    Does the residual track the observed brightness?  A correlation with the
    G magnitude or the reduced magnitude would point at the photocenter - albedo
    markings or an extended body - rather than at the ephemeris.

All five read the same per-transit reduction
(:func:`orbitdet.analysis.systematics.transit_series`), so they cannot disagree
about what a transit is or which rows contribute.  The reductions themselves are
pure functions in :mod:`orbitdet.analysis.systematics`; this module only draws
them.

Why the transit mean
--------------------
Within a transit the observing geometry is essentially fixed, so the samples
share one systematic offset and are not independent.  Treating 420 observations
as 420 independent samples would overstate every significance by the
within-transit sample count.  The transit mean is the independent unit, and it is
also the quantity the systematic error is the spread of.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.distribution import lombscargle_psd
from orbitdet.analysis.frames import analysis_frame
from orbitdet.analysis.periods import (
    ANNUAL_PERIOD_DAYS,
    GAIA_PRECESSION_PERIOD_DAYS,
    GAIA_SPIN_PERIOD_DAYS,
    SYNODIC_MONTH_DAYS,
    named_periods,
)
from orbitdet.analysis.statistics import ljung_box
from orbitdet.analysis.systematics import (
    TransitSeries,
    discrete_autocorrelation,
    fit_variogram_model,
    lomb_scargle_false_alarm,
    semivariogram,
    sine_scan,
    transit_series,
)
from orbitdet.analysis.transit import DEFAULT_TRANSIT_GAP_SECONDS
from orbitdet.visualization.base import (
    _make_hover_formatter,
    _set_suptitle,
    add_axes_legend,
)
from orbitdet.visualization.residual_base import ResidualPlot, _cfg_get

logger = logging.getLogger(__name__)

__all__ = [
    "TransitMeanAutocorrelation",
    "TransitMeanSemivariogram",
    "TransitMeanSineScan",
    "TransitMeanPeriodogram",
    "TransitMeanMagnitudeCorrelation",
    "GAIA_SPIN_PERIOD_DAYS",
    "GAIA_PRECESSION_PERIOD_DAYS",
    "ANNUAL_PERIOD_DAYS",
    "SYNODIC_MONTH_DAYS",
]

#: The physically motivated periods the sine scan tests by default, with the
#: effect each would indicate.  The rotation entry is the target's own, so the
#: list is resolved per figure from the observed body rather than fixed here;
#: see :func:`orbitdet.analysis.periods.named_periods`.

#: The two scan-frame components, with their display names.
_AXES: tuple[tuple[str, str], ...] = (
    ("al", "Along-scan"),
    ("ac", "Across-scan"),
)

#: Radians to milliarcseconds.
_RAD_TO_MAS = np.rad2deg(1.0) * 3600.0 * 1e3


def _scan_frame_series(access: ObservationAccess, include_rejected: bool = False):
    """Return the scan-frame residuals and photometry, read from the analysis frame.

    The scan-frame rotation is already applied by
    :func:`orbitdet.analysis.frames.analysis_frame`, so this only selects the
    rows that carry a finite scan angle and returns the rotated columns together
    with the photometry the same rows carry.  Returns ``None`` when no row has a
    scan angle (a non-scanning source).
    """
    frame = analysis_frame(access, unit=None, scan=True, normalized=False)
    al_col = "residual_along_scan_rad"
    ac_col = "residual_across_scan_rad"
    if "scan_angle" not in frame.columns or al_col not in frame.columns:
        logger.debug("No scan angles in the frame; skipping the systematics diagnostics.")
        return None
    frame = frame.loc[frame["scan_angle"].notna()]
    if not include_rejected and "rejected" in frame.columns:
        frame = frame.loc[~frame["rejected"].astype(bool)]
    if frame.empty:
        return None

    def _column(name):
        if name not in frame.columns:
            return None
        return frame[name].to_numpy("float64")

    return {
        "epochs": frame["epoch_tdb"].to_numpy("float64"),
        "al": frame[al_col].to_numpy("float64"),
        "ac": frame[ac_col].to_numpy("float64"),
        "g_mag": _column("g_mag"),
        "g_mag_reduced": _column("g_mag_reduced"),
        "phase_angle": _column("phase_angle"),
    }


class _TransitMeanPlot(ResidualPlot):
    """Shared plumbing for the five transit-mean diagnostics.

    Each subclass implements :meth:`_draw`, which receives the figure, the two
    panels and the per-transit series.  The transit reduction, the panel titles,
    the axis labels and the suptitle are handled here so the five figures stay
    consistent and a config change to one applies to all.
    """

    @property
    def transit_gap_seconds(self) -> float:
        """Epoch gap (seconds) above which a new transit starts, from the config."""
        return float(_cfg_get(self.cfg, "transit_gap_seconds", default=DEFAULT_TRANSIT_GAP_SECONDS))

    @property
    def unit(self) -> str:
        """Display unit for the residual axis, from the config."""
        return _cfg_get(self.cfg, "axes", "unit", default="mas")

    def series(self) -> TransitSeries:
        """Reduce the scan-frame residuals to per-transit means."""
        columns = _scan_frame_series(self.access, self.include_rejected and self.plot_outliers)
        if columns is None:
            raise ValueError(
                f"{type(self).__name__}: no observation with a scan angle and residuals "
                f"was found.  The transit decomposition is defined in the scan frame, so "
                f"a collection without scan angles cannot be analysed."
            )
        return transit_series(
            columns["epochs"],
            columns["al"],
            columns["ac"],
            gap_seconds=self.transit_gap_seconds,
            g_mag=columns["g_mag"],
            g_mag_reduced=columns["g_mag_reduced"],
            phase_angle=columns["phase_angle"],
        )

    def _values_in_unit(self, values: np.ndarray) -> np.ndarray:
        """Convert radians to the configured display unit."""
        if self.unit == "mas":
            return np.asarray(values, dtype=float) * _RAD_TO_MAS
        if self.unit == "arcsec":
            return np.asarray(values, dtype=float) * _RAD_TO_MAS * 1e-3
        if self.unit == "rad":
            return np.asarray(values, dtype=float)
        raise ValueError(f"Unknown unit '{self.unit}'; expected 'mas', 'arcsec' or 'rad'.")

    def named_periods(self) -> tuple[tuple[str, float], ...]:
        """Return the named periods to test, resolved for the observed body.

        The rotation entry is the target's own, so the same diagnostic asks a
        physically meaningful question of Triton (5.877 d) and of Nereid
        (0.483 d).  A body whose rotation period is unknown contributes the
        observer-only periods rather than a guessed one.
        """
        return named_periods(self._target_name(self.access.frame))

    def _make_figure(self):
        series = self.series()
        fig_w, fig_h = self._figure_size()
        fig, axs = plt.subplots(1, 2, figsize=(fig_w, fig_h), layout="constrained")

        for ax, (axis, title) in zip(axs, _AXES, strict=True):
            self._draw(ax, axis, title, series)

        suptitle = _cfg_get(
            self.cfg,
            "titles",
            "suptitle",
            default="",
        )
        try:
            suptitle = suptitle.format(target_name=self._target_name(self.access.frame))
        except Exception:
            pass
        _set_suptitle(fig, suptitle)
        return fig, axs

    def _draw(self, ax, axis: str, title: str, series: TransitSeries) -> None:
        """Draw one panel.  Implemented by each subclass."""
        raise NotImplementedError

    def _annotate(self, ax, text: str) -> None:
        """Write a statistics box in the panel's upper-left corner."""
        ax.annotate(
            text,
            xy=(0.02, 0.98),
            xycoords="axes fraction",
            ha="left",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )

    def _label_axes(self, ax, x_label: str, y_label: str) -> None:
        """Apply the configured axis labels and the hover readout."""
        ax.set_xlabel(_cfg_get(self.cfg, "axes", "x_label", default=x_label))
        ax.set_ylabel(_cfg_get(self.cfg, "axes", "y_label", default=y_label))
        ax.format_coord = _make_hover_formatter(
            _cfg_get(self.cfg, "axes", "hover_x_label", default=x_label),
            _cfg_get(self.cfg, "axes", "hover_y_label", default=y_label),
            datetime_x=False,
        )


class TransitMeanAutocorrelation(_TransitMeanPlot):
    """Discrete autocorrelation of the per-transit mean residuals.

    One panel per scan-frame component.  The correlation is the Edelson-Krolik
    discrete correlation function, binned in lag, with the ``+/-1.96/sqrt(N)``
    white-noise band drawn for reference: a point outside the band is a lag at
    which the series remembers itself.  The Ljung-Box ``Q`` statistic summarises
    the whole correlogram as one number.

    A significant positive correlation at short lags means the transit-to-transit
    scatter is not independent noise - it is a slowly varying error, and the
    formal errors understate it because they assume independence.
    """

    def _draw(self, ax, axis: str, title: str, series: TransitSeries) -> None:
        values = self._values_in_unit(getattr(series, f"mean_{axis}"))
        result = discrete_autocorrelation(
            series.epoch_days,
            values,
            n_bins=int(_cfg_get(self.cfg, "n_lag_bins", default=12)),
            min_pairs=int(_cfg_get(self.cfg, "min_pairs", default=3)),
        )

        if result.lag.size == 0:
            ax.text(0.5, 0.5, "Too few transits", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            return

        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.fill_between(
            result.lag,
            -1.96 * result.error,
            1.96 * result.error,
            color="grey",
            alpha=0.2,
            label=r"White-noise band ($\pm1.96/\sqrt{N}$)",
        )
        ax.errorbar(
            result.lag,
            result.correlation,
            yerr=result.error,
            marker="o",
            markersize=4,
            linewidth=1.0,
            capsize=2,
            label="Discrete autocorrelation",
        )
        ax.set_xscale("log")
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(title)
        self._label_axes(ax, "Lag [d]", "Correlation coefficient")

        q_statistic, q_p_value = ljung_box(
            values, lags=int(_cfg_get(self.cfg, "ljung_box_lags", default=10))
        )
        self._annotate(
            ax,
            f"Ljung-Box $Q$ = {q_statistic:.2f}\n"
            f"$p$ = {q_p_value:.3g}\n"
            f"{series.n_transits} transits",
        )
        add_axes_legend(ax, self.cfg, loc="upper right", fontsize=7)


class TransitMeanSemivariogram(_TransitMeanPlot):
    """Semivariogram of the per-transit mean residuals.

    One panel per scan-frame component.  The semivariance is half the mean squared
    difference of transit pairs at a given separation, so it measures how far
    apart two transits are rather than how correlated they are.  The sill (the
    series variance) and the nugget (the extrapolated zero-lag semivariance) are
    annotated: a series that reaches its sill immediately is white, and one that
    climbs to it over a range is correlated over that range.

    A parametric variogram is fitted to the binned curve and drawn over it as the
    reference.  The bins are a noisy estimate of one underlying shape, so the
    fitted curve is what the eye should read the structure from: a bin far off
    the curve is a departure from the fitted structure, not just a scatter point.
    The fit is weighted by pair count, so the sparse long-lag bins cannot drag it.

    The semivariogram is the companion to the autocorrelation because it does not
    assume a stationary mean.  A slow drift raises the semivariance at long lags
    instead of being subtracted away by the mean, which is exactly the failure
    mode a residual series with an unmodelled trend has.
    """

    def _draw(self, ax, axis: str, title: str, series: TransitSeries) -> None:
        values = self._values_in_unit(getattr(series, f"mean_{axis}"))
        result = semivariogram(
            series.epoch_days,
            values,
            n_bins=int(_cfg_get(self.cfg, "n_lag_bins", default=12)),
            min_pairs=int(_cfg_get(self.cfg, "min_pairs", default=3)),
        )

        if result.lag.size == 0:
            ax.text(0.5, 0.5, "Too few transits", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            return

        ax.plot(
            result.lag,
            result.semivariance,
            marker="o",
            markersize=4,
            linewidth=1.0,
            label="Empirical semivariance",
        )

        model = None
        if bool(_cfg_get(self.cfg, "fit_model", default=True)):
            model = fit_variogram_model(
                result,
                model=str(_cfg_get(self.cfg, "variogram_model", default="exponential")),
            )
            if np.isfinite(model.sill) and np.isfinite(model.range):
                # Evaluate on a dense log grid so the curve is smooth between the
                # bins, which sit at the bin means rather than on a regular grid.
                # Green keeps it distinct from the red nugget line and the black
                # sill line, which are the other two references on this panel.
                grid = np.geomspace(result.lag.min(), result.lag.max(), 400)
                ax.plot(
                    grid,
                    model.evaluate(grid),
                    color="tab:green",
                    linewidth=1.4,
                    label=f"{model.model.capitalize()} fit",
                )

        if np.isfinite(result.sill):
            ax.axhline(
                result.sill,
                color="black",
                linestyle="--",
                linewidth=0.8,
                label=f"Sill = {result.sill:.3g} {self.unit}$^2$",
            )
        if np.isfinite(result.nugget):
            ax.axhline(
                result.nugget,
                color="tab:red",
                linestyle=":",
                linewidth=0.8,
                label=f"Nugget = {result.nugget:.3g} {self.unit}$^2$",
            )
        ax.set_xscale("log")
        ax.set_title(title)
        self._label_axes(ax, "Lag [d]", f"Semivariance [{self.unit}$^2$]")

        range_text = f"{result.range:.3g} d" if np.isfinite(result.range) else "not reached"
        lines = [f"Range = {range_text}"]
        if model is not None and np.isfinite(model.range):
            # The fit's nugget and sill are anchored on the empirical ones, so
            # only its range and R^2 are worth the space.  A white series fits
            # with R^2 ~ 0, which is the correct answer but reads as a failed fit
            # when it is the only thing shown, so the empirical range stays above.
            lines.append(f"Fit range = {model.range:.3g} d, $R^2$ = {model.r_squared:.2f}")
        lines.append(f"{series.n_transits} transits")
        self._annotate(ax, "\n".join(lines))
        add_axes_legend(ax, self.cfg, loc="lower right", fontsize=7)


class TransitMeanSineScan(_TransitMeanPlot):
    """Amplitude of a sinusoid at each physically motivated period.

    One panel per scan-frame component.  For each trial period the residual series
    is fitted with ``c + a cos(2 pi t / P) + b sin(2 pi t / P)`` and the amplitude
    ``sqrt(a^2 + b^2)`` is plotted, with the periods that reach the configured
    significance level marked.  The named periods are the ones a physical effect
    would sit at: the target's own rotation (an albedo marking), Gaia's spin and
    precession (an attitude artefact), the synodic month and the year.

    This is the targeted counterpart of the periodogram.  A periodogram peak says
    "some period near here fits"; this says "the target's rotation accounts for
    this much amplitude at this significance", which is the claim a physical
    explanation actually needs.
    """

    def _draw(self, ax, axis: str, title: str, series: TransitSeries) -> None:
        values = self._values_in_unit(getattr(series, f"mean_{axis}"))
        named = self.named_periods()
        periods = np.array(
            [period for _, period in named]
            if _cfg_get(self.cfg, "use_named_periods", default=True)
            else list(_cfg_get(self.cfg, "trial_periods", default=[])),
            dtype=float,
        )
        if periods.size == 0:
            periods = np.array([period for _, period in named], dtype=float)

        result = sine_scan(series.epoch_days, values, periods)
        labels = (
            [label for label, _ in named]
            if _cfg_get(self.cfg, "use_named_periods", default=True)
            else [f"{period:.3g} d" for period in periods]
        )

        positions = np.arange(periods.size)
        significant = result.p_value < float(_cfg_get(self.cfg, "alpha", default=0.05))
        ax.bar(
            positions,
            result.amplitude,
            color=["tab:red" if flag else "tab:blue" for flag in significant],
            alpha=0.8,
        )
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(title)
        self._label_axes(ax, "Trial period", f"Amplitude [{self.unit}]")

        lines = [
            f"{label}: {amplitude:.3g} {self.unit} (p = {p:.2g})"
            for label, amplitude, p in zip(labels, result.amplitude, result.p_value, strict=True)
        ]
        self._annotate(ax, "\n".join(lines))


class TransitMeanPeriodogram(_TransitMeanPlot):
    """Lomb-Scargle periodogram of the per-transit mean residuals.

    One panel per scan-frame component.  The periodogram is the untargeted search:
    it asks which periods are present at all, without committing to a list.  The
    highest peak is annotated with its period and its false-alarm probability, so
    a peak height becomes a claim rather than a shape.

    The transit means are irregularly sampled - minutes apart within a visit,
    months apart between them - so the Lomb-Scargle estimator is the right one;
    a Welch PSD would need the series resampled onto a uniform grid, which would
    invent samples where there are none.
    """

    def _draw(self, ax, axis: str, title: str, series: TransitSeries) -> None:
        values = self._values_in_unit(getattr(series, f"mean_{axis}"))
        frequencies, power = lombscargle_psd(
            series.epoch_days,
            values,
            frequencies_per_decade=int(_cfg_get(self.cfg, "frequencies_per_decade", default=200)),
        )

        ax.plot(frequencies, power, linewidth=1.0)
        ax.set_xscale("log")
        ax.set_title(title)
        self._label_axes(ax, "Frequency [1/d]", "Normalized power")

        peak_index = int(np.argmax(power))
        peak_frequency = float(frequencies[peak_index])
        peak_power = float(power[peak_index])
        false_alarm = lomb_scargle_false_alarm(peak_power, series.n_transits, frequencies.size)

        ax.axvline(peak_frequency, color="tab:red", linestyle="--", linewidth=0.8)
        self._annotate(
            ax,
            f"Peak: {1.0 / peak_frequency:.3g} d\n"
            f"Power = {peak_power:.3g}\n"
            f"FAP = {false_alarm:.2g}\n"
            f"{series.n_transits} transits",
        )

        for label, period in self.named_periods():
            frequency = 1.0 / period
            if frequencies[0] <= frequency <= frequencies[-1]:
                ax.axvline(frequency, color="black", linestyle=":", linewidth=0.6, alpha=0.5)
                ax.annotate(
                    label,
                    xy=(frequency, 0.02),
                    xycoords=("data", "axes fraction"),
                    rotation=90,
                    ha="right",
                    va="bottom",
                    fontsize=6,
                    alpha=0.7,
                )


class TransitMeanMagnitudeCorrelation(_TransitMeanPlot):
    """Correlation between the per-transit mean residual and the observed magnitude.

    One panel per scan-frame component.  Each point is one transit, positioned by
    its G magnitude and its mean residual, with the ordinary least-squares line
    and the Pearson and Spearman coefficients annotated.

    A correlation here would point at the photocenter rather than at the
    ephemeris: Gaia's astrometric position is the brightness-weighted centroid of
    the body, so a change in the brightness distribution - an albedo marking
    rotating into view, or a body large enough to be resolved - moves the measured
    position without moving the body.  The reduced magnitude is the albedo proxy,
    because it has the phase function and the distance removed.
    """

    def _draw(self, ax, axis: str, title: str, series: TransitSeries) -> None:
        values = self._values_in_unit(getattr(series, f"mean_{axis}"))
        column = _cfg_get(self.cfg, "magnitude_column", default="g_mag")
        magnitudes = getattr(series, column, None)
        if magnitudes is None:
            raise ValueError(
                f"TransitMeanMagnitudeCorrelation: the standard frame carries no "
                f"'{column}' column.  Rebuild the collection with a source that "
                f"reports photometry."
            )

        finite = np.isfinite(magnitudes) & np.isfinite(values)
        if finite.sum() < 3:
            ax.text(
                0.5,
                0.5,
                f"Too few transits with '{column}'",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(title)
            return

        x = magnitudes[finite]
        y = values[finite]
        ax.scatter(x, y, s=18, alpha=0.8, label="Transit mean")
        ax.axhline(0.0, color="black", linewidth=0.8)

        slope, intercept = np.polyfit(x, y, 1)
        grid = np.linspace(x.min(), x.max(), 50)
        ax.plot(grid, slope * grid + intercept, color="tab:red", linewidth=1.0, label="OLS fit")

        pearson_r, pearson_p = pearsonr(x, y)
        spearman_rho, spearman_p = spearmanr(x, y)
        ax.set_title(title)
        self._label_axes(ax, f"{column} [mag]", f"Mean residual [{self.unit}]")
        self._annotate(
            ax,
            f"Pearson $r$ = {pearson_r:.3f} ($p$ = {pearson_p:.2g})\n"
            f"Spearman $\\rho$ = {spearman_rho:.3f} ($p$ = {spearman_p:.2g})\n"
            f"Slope = {slope:.3g} {self.unit}/mag\n"
            f"{int(finite.sum())} transits",
        )
        add_axes_legend(ax, self.cfg, loc="upper right", fontsize=7)
