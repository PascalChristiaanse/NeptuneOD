"""One row per systematics diagnostic, per scan-frame component.

The five systematics figures each show one diagnostic in full.  This table is the
reduction: for each diagnostic and each scan-frame component, the statistic that
decides whether the residual series carries structure, its significance, and the
sample it rests on.

The diagnostics are the ones the figures draw, read from the same pure functions
in :mod:`orbitdet.analysis.systematics`, so the table and the figures cannot
disagree:

``autocorrelation``
    The lag-1 discrete autocorrelation and the Ljung-Box ``Q`` over the first
    ``ljung_box_lags`` lags.  A significant ``Q`` means the transit-to-transit
    scatter is not independent noise.
``semivariogram``
    The nugget, the sill and the range.  A range that is reached means the series
    is correlated over that separation; a nugget near the sill means it is white.
``sine_scan``
    The largest fitted amplitude among the named physical periods, with its
    period and p-value.  This is the strongest single-period claim the data
    supports.
``periodogram``
    The highest Lomb-Scargle peak, its period and its false-alarm probability.
    This is the untargeted counterpart of the sine scan.
``magnitude``
    The Pearson correlation between the transit-mean residual and the observed G
    magnitude, with its p-value.  A correlation would point at the photocenter
    rather than at the ephemeris.

A diagnostic that cannot be computed on the collection (too few transits, no
photometry) is reported with NaN statistics rather than dropped, so a missing
diagnostic is visible rather than absent.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.distribution import lombscargle_psd
from orbitdet.analysis.frames import analysis_frame
from orbitdet.analysis.periods import named_periods
from orbitdet.analysis.statistics import ljung_box
from orbitdet.analysis.systematics import (
    discrete_autocorrelation,
    lomb_scargle_false_alarm,
    semivariogram,
    sine_scan,
    transit_series,
)
from orbitdet.analysis.transit import DEFAULT_TRANSIT_GAP_SECONDS

logger = logging.getLogger(__name__)

__all__ = ["build_systematics_frame", "COLUMNS"]

#: Radians to milliarcseconds.
_RAD_TO_MAS = np.rad2deg(1.0) * 3600.0 * 1e3

#: The two scan-frame components, in output order, with their display names.
_AXES: tuple[tuple[str, str], ...] = (
    ("al", "Along-scan"),
    ("ac", "Across-scan"),
)

#: The physically motivated periods the sine scan tests, with the effect each
#: would indicate.  Resolved per collection from the observed body, because the
#: rotation entry is the target's own; see
#: :func:`orbitdet.analysis.periods.named_periods`.  The list lives in the
#: analysis layer rather than here so the figures and this table cannot drift.

#: Columns the table derives, in output order.
COLUMNS: tuple[str, ...] = (
    "diagnostic",
    "component",
    "statistic",
    "value",
    "p_value",
    "n_transits",
    "verdict",
)


def _scan_frame_columns(access: ObservationAccess, include_rejected: bool = False):
    """Return the scan-frame residuals and photometry, read from the analysis frame.

    Returns ``None`` when no row carries a scan angle, which is the case for a
    non-scanning source.
    """
    frame = analysis_frame(access, unit=None, scan=True, normalized=False)
    al_col = "residual_along_scan_rad"
    ac_col = "residual_across_scan_rad"
    if "scan_angle" not in frame.columns or al_col not in frame.columns:
        logger.debug("No scan angles in the frame; skipping the systematics table.")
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


def _verdict(value: float, p_value: float, alpha: float) -> str:
    """Render a statistic and its p-value as a verdict word.

    A statistic with no p-value is not a test - the nugget and the sill describe
    the series rather than deciding anything about it - so it gets an empty
    verdict rather than a misleading "not significant".
    """
    if not np.isfinite(value):
        return "undefined"
    if not np.isfinite(p_value):
        return ""
    return "significant" if p_value < alpha else "not significant"


def build_systematics_frame(
    access: ObservationAccess,
    transit_gap_seconds: float = DEFAULT_TRANSIT_GAP_SECONDS,
    include_rejected: bool = False,
    n_lag_bins: int = 12,
    ljung_box_lags: int = 10,
    alpha: float = 0.05,
    magnitude_column: str = "g_mag",
) -> pd.DataFrame:
    """Tabulate the systematics diagnostics of the Gaia residuals.

    Parameters
    ----------
    access : ObservationAccess
        The access layer whose derived frame is read.  Only rows carrying a scan
        angle contribute; a collection without one raises, because the transit
        decomposition is defined in the scan frame.
    transit_gap_seconds : float
        Epoch gap above which a new transit starts.  Defaults to
        :data:`~orbitdet.analysis.transit.DEFAULT_TRANSIT_GAP_SECONDS` (30 min).
    include_rejected : bool
        Whether rows removed by outlier rejection contribute.  Defaults to
        ``False``: the diagnostics describe the fit's input set.
    n_lag_bins : int
        Log-spaced lag bins for the autocorrelation and the semivariogram.
    ljung_box_lags : int
        Number of lags the Ljung-Box statistic sums over.
    alpha : float
        Significance level the verdict is drawn at.
    magnitude_column : str
        Standard-frame column the magnitude diagnostic correlates against:
        ``"g_mag"`` (observed brightness) or ``"g_mag_reduced"`` (albedo proxy).

    Returns
    -------
    pd.DataFrame
        One row per diagnostic and scan-frame component, with the columns listed
        in :data:`COLUMNS`.

    Raises
    ------
    ValueError
        If the collection carries no scan angle.
    """
    columns = _scan_frame_columns(access, include_rejected)
    if columns is None:
        raise ValueError(
            "The systematics table needs a collection with scan angles and "
            "residuals: the transit decomposition is defined in the scan frame, "
            "so a collection without scan angles cannot be summarised."
        )

    series = transit_series(
        columns["epochs"],
        columns["al"],
        columns["ac"],
        gap_seconds=transit_gap_seconds,
        g_mag=columns["g_mag"],
        g_mag_reduced=columns["g_mag_reduced"],
        phase_angle=columns["phase_angle"],
    )
    target_name = _target_name(access)

    records = []
    for axis, label in _AXES:
        values = getattr(series, f"mean_{axis}") * _RAD_TO_MAS
        records.extend(
            _autocorrelation_records(label, series, values, n_lag_bins, ljung_box_lags, alpha)
        )
        records.extend(_semivariogram_records(label, series, values, n_lag_bins, alpha))
        records.extend(_sine_scan_records(label, series, values, target_name, alpha))
        records.extend(_periodogram_records(label, series, values, alpha))
        records.extend(_magnitude_records(label, series, values, magnitude_column, alpha))

    return pd.DataFrame(records, columns=list(COLUMNS))


def _target_name(access: ObservationAccess) -> str | None:
    """The observed body's name, which selects the rotation period to test."""
    frame = access.frame
    if "observed_object" in frame.columns:
        names = frame["observed_object"].dropna()
        if not names.empty:
            return str(names.iloc[0])
    return None


def _record(diagnostic, component, statistic, value, p_value, n_transits, alpha):
    """Assemble one table row."""
    return {
        "diagnostic": diagnostic,
        "component": component,
        "statistic": statistic,
        "value": float(value),
        "p_value": float(p_value),
        "n_transits": int(n_transits),
        "verdict": _verdict(value, p_value, alpha),
    }


def _autocorrelation_records(label, series, values, n_lag_bins, ljung_box_lags, alpha):
    """Lag-1 correlation and the Ljung-Box statistic."""
    result = discrete_autocorrelation(series.epoch_days, values, n_bins=n_lag_bins)
    lag_one = float(result.correlation[0]) if result.correlation.size else np.nan
    q_statistic, q_p_value = ljung_box(values, lags=ljung_box_lags)
    return [
        _record(
            "autocorrelation", label, "lag-1 correlation", lag_one, np.nan, series.n_transits, alpha
        ),
        _record(
            "autocorrelation",
            label,
            "Ljung-Box Q",
            q_statistic,
            q_p_value,
            series.n_transits,
            alpha,
        ),
    ]


def _semivariogram_records(label, series, values, n_lag_bins, alpha):
    """Nugget, sill and range."""
    result = semivariogram(series.epoch_days, values, n_bins=n_lag_bins)
    n = series.n_transits
    return [
        _record("semivariogram", label, "nugget", result.nugget, np.nan, n, alpha),
        _record("semivariogram", label, "sill", result.sill, np.nan, n, alpha),
        _record("semivariogram", label, "range", result.range, np.nan, n, alpha),
    ]


def _sine_scan_records(label, series, values, target_name, alpha):
    """The strongest named period."""
    named = named_periods(target_name)
    periods = np.array([period for _, period in named], dtype=float)
    result = sine_scan(series.epoch_days, values, periods)
    if not np.any(np.isfinite(result.amplitude)):
        return [
            _record(
                "sine_scan",
                label,
                "strongest named period",
                np.nan,
                np.nan,
                series.n_transits,
                alpha,
            )
        ]
    best = int(np.nanargmax(result.amplitude))
    name = named[best][0]
    return [
        _record(
            "sine_scan",
            label,
            f"amplitude at {name} ({periods[best]:.3g} d)",
            result.amplitude[best],
            result.p_value[best],
            series.n_transits,
            alpha,
        )
    ]


def _periodogram_records(label, series, values, alpha):
    """The highest Lomb-Scargle peak and its false-alarm probability."""
    try:
        frequencies, power = lombscargle_psd(series.epoch_days, values)
    except ValueError:
        return [
            _record("periodogram", label, "peak power", np.nan, np.nan, series.n_transits, alpha)
        ]
    # A constant series makes SciPy return a scalar rather than a grid, and a
    # degenerate grid has no peak to report.
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
    power = np.atleast_1d(np.asarray(power, dtype=float))
    if frequencies.size == 0 or power.size != frequencies.size:
        return [
            _record("periodogram", label, "peak power", np.nan, np.nan, series.n_transits, alpha)
        ]
    peak = int(np.argmax(power))
    if (
        not np.isfinite(power[peak])
        or not np.isfinite(frequencies[peak])
        or frequencies[peak] <= 0.0
    ):
        return [
            _record("periodogram", label, "peak power", np.nan, np.nan, series.n_transits, alpha)
        ]
    false_alarm = lomb_scargle_false_alarm(float(power[peak]), series.n_transits, frequencies.size)
    return [
        _record(
            "periodogram",
            label,
            f"peak power at {1.0 / frequencies[peak]:.3g} d",
            float(power[peak]),
            false_alarm,
            series.n_transits,
            alpha,
        )
    ]


def _magnitude_records(label, series, values, magnitude_column, alpha):
    """Pearson correlation with the configured magnitude column."""
    magnitudes = getattr(series, magnitude_column, None)
    statistic = f"Pearson r vs {magnitude_column}"
    if magnitudes is None:
        return [_record("magnitude", label, statistic, np.nan, np.nan, series.n_transits, alpha)]
    finite = np.isfinite(magnitudes) & np.isfinite(values)
    if finite.sum() < 3:
        return [_record("magnitude", label, statistic, np.nan, np.nan, int(finite.sum()), alpha)]
    correlation, p_value = pearsonr(magnitudes[finite], values[finite])
    return [
        _record(
            "magnitude",
            label,
            statistic,
            float(correlation),
            float(p_value),
            int(finite.sum()),
            alpha,
        )
    ]
