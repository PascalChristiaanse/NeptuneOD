"""Time-domain diagnostics for structure in a residual series.

A residual series that is white has no memory: each transit's mean is an
independent draw, the scatter between transits is the same at every separation,
and no sinusoid fits better than chance.  A residual series that is *not* white
has structure, and the shape of that structure is what says whether the excess
scatter is a modelling error (a period the ephemeris does not carry), an
observing artefact (a scan or attitude period), or a photometric effect (albedo
or an extended body).

This module holds the four reductions that answer that question, as pure
functions over ``(times, values)``:

``discrete_autocorrelation``
    The Edelson-Krolik discrete correlation function.  Irregular sampling means
    no two pairs share a lag, so the correlation is binned in lag rather than
    evaluated at integer multiples of a cadence.
``semivariogram``
    Half the mean squared difference of pairs at a given separation.  Unlike the
    autocorrelation it does not assume a stationary mean, so a drift shows up as
    a rising sill rather than as a spurious correlation.
``sine_scan``
    The amplitude and significance of a sinusoid at each trial period, from a
    linear least-squares fit.  This is the targeted counterpart of the
    periodogram: it asks "how much of this period is there", not "is there a
    period".
``lomb_scargle_false_alarm``
    The probability that the periodogram's highest peak arises from noise, which
    is what turns a peak height into a claim.

The transit means these operate on come from
:func:`orbitdet.analysis.transit.compute_transit_error_components`, so the
diagnostics and the random/systematic decomposition cannot disagree about what a
transit is.

Why the transit mean and not the observation
--------------------------------------------
Within a transit the observing geometry is essentially fixed, so the samples are
not independent: they share one systematic offset.  Treating 420 observations as
420 independent samples would overstate every significance by the within-transit
sample count.  The transit mean is the independent unit, and it is also the
quantity the systematic error is the spread of.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import f as f_dist

from .transit import DEFAULT_TRANSIT_GAP_SECONDS, compute_transit_error_components

__all__ = [
    "AutocorrelationResult",
    "SemivariogramResult",
    "SineScanResult",
    "TransitSeries",
    "VariogramModel",
    "discrete_autocorrelation",
    "fit_variogram_model",
    "semivariogram",
    "sine_scan",
    "lomb_scargle_false_alarm",
    "lag_bins",
    "transit_series",
]

#: The variogram models :func:`fit_variogram_model` can fit.
#:
#: Each is parameterised by a nugget, a total sill and a *practical* range: the
#: lag at which the model reaches 95% of the sill, which is the same definition
#: :func:`_range_from_sill` applies to the empirical curve.  That makes the
#: fitted range directly comparable to the annotated one.
VARIOGRAM_MODELS = ("exponential", "spherical", "gaussian")

#: The lag, as a fraction of the spherical model's sill-reaching range, at which
#: the spherical shape reaches 95% of the sill.  Solving ``1.5 x - 0.5 x^3 = 0.95``
#: gives ``x = 0.8114``; dividing by it puts the 95% point on the practical range,
#: which is the convention the exponential and gaussian families already use.
_SPHERICAL_95_POINT = 0.8114013518995459


@dataclass
class AutocorrelationResult:
    """Result of :func:`discrete_autocorrelation`.

    All arrays are per lag bin, in ascending lag order.  A bin with no pair is
    dropped, so the arrays are shorter than the requested bin count when the
    sampling is sparse.
    """

    #: Mean separation of the pairs in each bin, in the input time unit.
    lag: np.ndarray
    #: Discrete correlation coefficient per bin.
    correlation: np.ndarray
    #: Number of pairs per bin.
    pairs: np.ndarray
    #: Standard error of the correlation per bin, ``1 / sqrt(pairs)``.
    error: np.ndarray


@dataclass
class SemivariogramResult:
    """Result of :func:`semivariogram`.

    All arrays are per lag bin, in ascending lag order.
    """

    #: Mean separation of the pairs in each bin, in the input time unit.
    lag: np.ndarray
    #: Semivariance per bin, in the square of the input value unit.
    semivariance: np.ndarray
    #: Number of pairs per bin.
    pairs: np.ndarray
    #: The series variance, which is the sill a stationary series reaches.
    sill: float
    #: The extrapolated zero-lag semivariance, i.e. the nugget.
    nugget: float
    #: The smallest lag at which the semivariance reaches 95% of the sill, or
    #: NaN when it never does.
    range: float


@dataclass
class VariogramModel:
    """A parametric variogram fitted to an empirical semivariogram.

    The model is the reference curve drawn over the binned semivariance: it says
    what a series with this nugget, sill and range *would* look like, so a bin
    that sits far off the curve is a departure from the fitted structure rather
    than just a scatter point.

    All three parameters are in the units of the semivariogram: the nugget and
    the sill in the square of the value unit, the range in the time unit.
    """

    #: Model family, one of :data:`VARIOGRAM_MODELS`.
    model: str
    #: Extrapolated zero-lag semivariance.
    nugget: float
    #: Total sill, i.e. the plateau the model approaches.
    sill: float
    #: Practical range: the lag at which the model reaches 95% of the sill.
    range: float
    #: Weighted coefficient of determination of the fit, in ``[0, 1]``.
    r_squared: float

    def evaluate(self, lag: np.ndarray) -> np.ndarray:
        """Return the model semivariance at each lag."""
        return _variogram_curve(
            np.asarray(lag, dtype=float), self.model, self.nugget, self.sill, self.range
        )


@dataclass
class SineScanResult:
    """Result of :func:`sine_scan`.

    All arrays are per trial period, in the order the periods were given.
    """

    #: The trial periods, in the input time unit.
    period: np.ndarray
    #: Fitted amplitude of the sinusoid at each period, in the value unit.
    amplitude: np.ndarray
    #: Multiple correlation coefficient ``R`` of the fit at each period.
    multiple_r: np.ndarray
    #: F-test p-value of the fit at each period.
    p_value: np.ndarray
    #: Number of samples the fit rests on.
    n_samples: int


@dataclass
class TransitSeries:
    """Per-transit means of a scan-frame residual series.

    This is the independent unit the systematics diagnostics operate on: within
    a transit the observing geometry is fixed, so the samples share one
    systematic offset and are not independent draws.

    All angular quantities are in radians, and the arrays are in ascending epoch
    order.
    """

    #: Mean epoch of each transit, in days since J2000 TDB.
    epoch_days: np.ndarray
    #: Mean along-scan residual of each transit, in radians.
    mean_al: np.ndarray
    #: Mean across-scan residual of each transit, in radians.
    mean_ac: np.ndarray
    #: Number of observations in each transit.
    count: np.ndarray
    #: Per-transit G-band magnitude, or NaN where the source reports none.
    g_mag: np.ndarray
    #: Per-transit reduced G-band magnitude, or NaN where unavailable.
    g_mag_reduced: np.ndarray
    #: Per-transit solar phase angle in radians, or NaN where unavailable.
    phase_angle: np.ndarray
    #: Number of observations the transit decomposition rests on.
    n_observations: int

    @property
    def n_transits(self) -> int:
        """Number of transits in the series."""
        return int(self.epoch_days.size)


def transit_series(
    epochs: np.ndarray,
    al: np.ndarray,
    ac: np.ndarray,
    *,
    gap_seconds: float = DEFAULT_TRANSIT_GAP_SECONDS,
    g_mag: np.ndarray | None = None,
    g_mag_reduced: np.ndarray | None = None,
    phase_angle: np.ndarray | None = None,
) -> TransitSeries:
    """Reduce a per-observation scan-frame series to per-transit means.

    The transit grouping is
    :func:`orbitdet.analysis.transit.compute_transit_error_components`', so the
    diagnostics and the random/systematic decomposition agree on what a transit
    is.  The photometric columns are averaged over the same groups; they are
    constant within a transit in the archive, so the mean is the transit's value
    and a transit with no photometry comes back as NaN.

    Parameters
    ----------
    epochs : np.ndarray
        Observation epochs, in seconds since J2000 TDB.
    al, ac : np.ndarray
        Along-scan and across-scan residuals, in radians.
    gap_seconds : float
        Epoch gap above which a new transit starts.
    g_mag, g_mag_reduced, phase_angle : np.ndarray, optional
        Per-observation photometry, aligned with ``epochs``.  Omitted columns
        come back as all-NaN.

    Returns
    -------
    TransitSeries
        The per-transit reduction, in ascending epoch order.
    """
    epochs = np.asarray(epochs, dtype=float).ravel()
    al = np.asarray(al, dtype=float).ravel()
    ac = np.asarray(ac, dtype=float).ravel()
    if not (epochs.size == al.size == ac.size):
        raise ValueError(
            f"epochs, al and ac must have matching lengths, got "
            f"{epochs.size}, {al.size}, {ac.size}."
        )

    # One mask for every column, applied before the transit decomposition, so the
    # photometry stays aligned with the residuals the decomposition labels.  The
    # decomposition drops non-finite rows and sorts by epoch itself; doing it here
    # first means the labels it returns index the arrays this function holds.
    finite = np.isfinite(epochs) & np.isfinite(al) & np.isfinite(ac)
    order = np.argsort(epochs[finite], kind="stable")
    epochs = epochs[finite][order]
    al = al[finite][order]
    ac = ac[finite][order]

    def _aligned(values):
        if values is None:
            return None
        values = np.asarray(values, dtype=float).ravel()
        if values.size != finite.size:
            raise ValueError(
                f"photometry must align with the residuals, got {values.size} values "
                f"for {finite.size} observations."
            )
        return values[finite][order]

    g_mag = _aligned(g_mag)
    g_mag_reduced = _aligned(g_mag_reduced)
    phase_angle = _aligned(phase_angle)

    components = compute_transit_error_components(epochs, al, ac, gap_seconds=gap_seconds)
    labels = components.transit_id
    n_transits = components.transit_epoch.size

    def _per_transit(values):
        if values is None:
            return np.full(n_transits, np.nan)
        means = np.full(n_transits, np.nan)
        for j in range(n_transits):
            segment = values[labels == j]
            # A transit whose photometry is entirely null keeps NaN rather than
            # warning about an empty slice.
            if segment.size and np.any(np.isfinite(segment)):
                means[j] = float(np.nanmean(segment))
        return means

    return TransitSeries(
        epoch_days=components.transit_epoch / 86400.0,
        mean_al=components.transit_mean_al,
        mean_ac=components.transit_mean_ac,
        count=components.transit_count,
        g_mag=_per_transit(g_mag),
        g_mag_reduced=_per_transit(g_mag_reduced),
        phase_angle=_per_transit(phase_angle),
        n_observations=int(components.epochs.size),
    )


def lag_bins(
    times: np.ndarray,
    *,
    n_bins: int = 12,
) -> np.ndarray:
    """Return log-spaced lag-bin edges spanning the series' separations.

    The separations of an irregular series span decades - Gaia's transits are
    minutes apart within a visit and months apart between them - so linear bins
    would put every pair in the first bin.  Log spacing gives each decade the
    same number of bins.

    Parameters
    ----------
    times : np.ndarray
        Sample times, in any unit.  Non-finite entries are ignored.
    n_bins : int
        Number of bins to produce.

    Returns
    -------
    np.ndarray
        ``n_bins + 1`` ascending edges, or an empty array when the series has
        fewer than two distinct times.
    """
    times = np.asarray(times, dtype=float)
    times = times[np.isfinite(times)]
    if times.size < 2:
        return np.zeros(0)

    separations = _pairwise_separations(times)
    positive = separations[separations > 0.0]
    if positive.size == 0:
        return np.zeros(0)

    low = float(positive.min())
    high = float(positive.max())
    if high <= low:
        # Every pair shares one separation; a single bin is the honest answer.
        return np.array([low * (1.0 - 1e-9), high * (1.0 + 1e-9)])
    return np.geomspace(low, high, num=n_bins + 1)


def discrete_autocorrelation(
    times: np.ndarray,
    values: np.ndarray,
    *,
    bins: np.ndarray | None = None,
    n_bins: int = 12,
    min_pairs: int = 3,
) -> AutocorrelationResult:
    """Edelson-Krolik discrete correlation function of an irregular series.

    For each lag bin ``k`` holding ``N_k`` pairs ``(i, j)``::

        rho_k = (1 / N_k) * sum_(i,j in k) (z_i - zbar)(z_j - zbar) / sigma^2

    where ``z`` is the mean-centred series and ``sigma^2`` its sample variance.
    The estimator is the standard one for unevenly sampled data: it pairs every
    sample with every other, bins the pairs by separation, and averages the
    normalized products.  It is not restricted to ``i < j``, so each pair
    contributes twice and the result is symmetric in the sign of the lag; that
    is what makes it comparable to the ordinary autocorrelation at positive
    lags.

    Parameters
    ----------
    times : np.ndarray
        Sample times, in any unit.  The lags come back in that unit.
    values : np.ndarray
        Sample values.  Non-finite pairs are dropped.
    bins : np.ndarray, optional
        Ascending bin edges.  Defaults to :func:`lag_bins` with ``n_bins``.
    n_bins : int
        Bin count used when ``bins`` is not given.
    min_pairs : int
        Bins holding fewer pairs are dropped, because a correlation from one or
        two pairs is noise.

    Returns
    -------
    AutocorrelationResult
        Empty arrays when the series is too short or constant.
    """
    times, values = _clean_pair(times, values)
    if times.size < 3:
        return _empty_autocorrelation()

    centered = values - values.mean()
    variance = float(np.var(values, ddof=1))
    if not np.isfinite(variance) or variance <= 0.0:
        return _empty_autocorrelation()

    edges = lag_bins(times, n_bins=n_bins) if bins is None else np.asarray(bins, dtype=float)
    if edges.size < 2:
        return _empty_autocorrelation()

    separations, products = _pairwise_products(times, centered)
    index = np.digitize(separations, edges) - 1
    inside = (index >= 0) & (index < edges.size - 1)

    lags, correlations, counts, errors = [], [], [], []
    for k in range(edges.size - 1):
        selected = inside & (index == k)
        count = int(selected.sum())
        if count < min_pairs:
            continue
        lags.append(float(separations[selected].mean()))
        correlations.append(float(products[selected].sum()) / (count * variance))
        counts.append(count)
        errors.append(1.0 / np.sqrt(count))

    return AutocorrelationResult(
        lag=np.asarray(lags, dtype=float),
        correlation=np.asarray(correlations, dtype=float),
        pairs=np.asarray(counts, dtype=int),
        error=np.asarray(errors, dtype=float),
    )


def semivariogram(
    times: np.ndarray,
    values: np.ndarray,
    *,
    bins: np.ndarray | None = None,
    n_bins: int = 12,
    min_pairs: int = 3,
) -> SemivariogramResult:
    """Binned semivariogram of an irregular series.

    For each lag bin ``k`` holding ``N_k`` pairs::

        gamma_k = (1 / 2 N_k) * sum_(i,j in k) (z_i - z_j)^2

    The semivariogram is the spatial-statistics counterpart of the
    autocorrelation and is used here because it does not assume a stationary
    mean: a slow drift raises the semivariance at long lags instead of being
    removed by the mean subtraction.  A white series is flat at the sill from the
    first bin; a correlated one starts near the nugget and rises to the sill over
    the range.

    Parameters
    ----------
    times : np.ndarray
        Sample times, in any unit.  The lags come back in that unit.
    values : np.ndarray
        Sample values.  Non-finite pairs are dropped.
    bins : np.ndarray, optional
        Ascending bin edges.  Defaults to :func:`lag_bins` with ``n_bins``.
    n_bins : int
        Bin count used when ``bins`` is not given.
    min_pairs : int
        Bins holding fewer pairs are dropped.

    Returns
    -------
    SemivariogramResult
        Empty arrays when the series is too short.
    """
    times, values = _clean_pair(times, values)
    if times.size < 3:
        return _empty_semivariogram()

    edges = lag_bins(times, n_bins=n_bins) if bins is None else np.asarray(bins, dtype=float)
    if edges.size < 2:
        return _empty_semivariogram()

    separations, squared_differences = _pairwise_squared_differences(times, values)
    index = np.digitize(separations, edges) - 1
    inside = (index >= 0) & (index < edges.size - 1)

    lags, semivariances, counts = [], [], []
    for k in range(edges.size - 1):
        selected = inside & (index == k)
        count = int(selected.sum())
        if count < min_pairs:
            continue
        lags.append(float(separations[selected].mean()))
        semivariances.append(0.5 * float(squared_differences[selected].mean()))
        counts.append(count)

    lag = np.asarray(lags, dtype=float)
    gamma = np.asarray(semivariances, dtype=float)
    sill = float(np.var(values, ddof=1))
    return SemivariogramResult(
        lag=lag,
        semivariance=gamma,
        pairs=np.asarray(counts, dtype=int),
        sill=sill,
        nugget=_extrapolate_nugget(lag, gamma),
        range=_range_from_sill(lag, gamma, sill),
    )


def _variogram_curve(
    lag: np.ndarray,
    model: str,
    nugget: float,
    sill: float,
    range_: float,
) -> np.ndarray:
    """Evaluate a variogram model at *lag*.

    The three families are the standard ones, each written in terms of its
    *practical* range ``a`` - the lag at which the curve reaches 95% of the sill
    - so the fitted range means the same thing as the empirical one:

    ``exponential``
        ``nugget + (sill - nugget) * (1 - exp(-3 h / a))``
    ``spherical``
        ``nugget + (sill - nugget) * (1.5 x - 0.5 x^3)`` with ``x = h / (0.8114 a)``
        clipped to ``[0, 1]``, so the curve reaches the sill at ``0.8114 a`` and
        the 95% point lands on ``a``.
    ``gaussian``
        ``nugget + (sill - nugget) * (1 - exp(-3 (h/a)^2))``

    The constants are chosen so that every family reaches 95% of the sill at
    ``h = a``: ``1 - exp(-3) = 0.9502`` for the exponential, ``1 - exp(-3) =
    0.9502`` for the gaussian at ``h = a``, and ``1.5 x - 0.5 x^3 = 0.95`` at
    ``x = 0.8114`` for the spherical.  That is what makes the fitted range
    comparable to the empirical one, which is also defined at 95% of the sill.

    Parameters
    ----------
    lag : np.ndarray
        Separations at which to evaluate the model.
    model : str
        One of :data:`VARIOGRAM_MODELS`.
    nugget, sill : float
        The zero-lag semivariance and the plateau.
    range_ : float
        The practical range.

    Returns
    -------
    np.ndarray
        The model semivariance at each lag.
    """
    lag = np.asarray(lag, dtype=float)
    amplitude = sill - nugget
    if not np.isfinite(amplitude) or not np.isfinite(range_) or range_ <= 0.0:
        return np.full(lag.shape, np.nan)

    scaled = lag / range_
    if model == "exponential":
        shape = 1.0 - np.exp(-3.0 * scaled)
    elif model == "spherical":
        # The spherical shape reaches its sill at x = 1, which is 0.8114 of the
        # practical range, so the shape is rescaled to put the 95% point on it.
        inner = np.clip(scaled * _SPHERICAL_95_POINT, 0.0, 1.0)
        shape = 1.5 * inner - 0.5 * inner**3
    elif model == "gaussian":
        shape = 1.0 - np.exp(-3.0 * scaled**2)
    else:
        raise ValueError(f"Unknown variogram model '{model}'. Known: {VARIOGRAM_MODELS}.")
    return nugget + amplitude * shape


def fit_variogram_model(
    result: SemivariogramResult,
    *,
    model: str = "exponential",
) -> VariogramModel:
    """Fit a parametric variogram to a binned semivariogram.

    The fit is a weighted least-squares fit in which each bin is weighted by its
    pair count, so a bin resting on four pairs cannot pull the curve as hard as
    one resting on two hundred.  That is the usual weighting for an empirical
    variogram, where the bin variance falls as the pair count rises.

    The parameters are bounded to keep the fit physical: the nugget lies in
    ``[0, sill]``, the sill in ``[0.5, 2]`` times the series variance and the
    range in ``[min(lag), max(lag)]``.  Without the bounds the optimiser happily
    returns a negative nugget or a range shorter than the first bin, both of
    which describe a curve the data cannot support.  Anchoring the sill on the
    series variance rather than on the largest bin matters: a single noisy
    long-lag bin can sit far above the variance, and a sill fitted to it would
    describe a plateau the series never reaches.

    Parameters
    ----------
    result : SemivariogramResult
        The binned semivariogram to fit.
    model : str
        One of :data:`VARIOGRAM_MODELS`.

    Returns
    -------
    VariogramModel
        The fitted parameters, with NaN parameters when the semivariogram has
        too few bins to constrain a three-parameter curve.
    """
    from scipy.optimize import curve_fit

    if model not in VARIOGRAM_MODELS:
        raise ValueError(f"Unknown variogram model '{model}'. Known: {VARIOGRAM_MODELS}.")

    lag = np.asarray(result.lag, dtype=float)
    gamma = np.asarray(result.semivariance, dtype=float)
    pairs = np.asarray(result.pairs, dtype=float)
    finite = np.isfinite(lag) & np.isfinite(gamma) & (pairs > 0)
    lag, gamma, pairs = lag[finite], gamma[finite], pairs[finite]
    if lag.size < 3:
        return VariogramModel(model, *(float("nan"),) * 4)

    # The series variance is the sill a stationary series reaches, so it is the
    # right anchor for the plateau.  A non-stationary series (a drift) pushes the
    # long-lag bins above it, which is exactly what the semivariogram is there to
    # show; the fit must not chase those bins into an unphysical plateau.
    sill_anchor = (
        float(result.sill)
        if np.isfinite(result.sill) and result.sill > 0.0
        else float(np.median(gamma))
    )
    if not np.isfinite(sill_anchor) or sill_anchor <= 0.0:
        return VariogramModel(model, *(float("nan"),) * 4)

    lower = [0.0, 0.5 * sill_anchor, float(lag.min())]
    upper = [sill_anchor, 2.0 * sill_anchor, float(lag.max())]
    # Start from the empirical estimates the plot already annotates, which are
    # the natural first guess for the same three quantities.
    nugget_0 = float(result.nugget) if np.isfinite(result.nugget) else 0.0
    range_0 = float(result.range) if np.isfinite(result.range) else float(np.median(lag))
    start = [
        float(np.clip(nugget_0, lower[0], upper[0])),
        float(np.clip(sill_anchor, lower[1], upper[1])),
        float(np.clip(range_0, lower[2], upper[2])),
    ]

    def _model(h, nugget, sill, range_):
        return _variogram_curve(h, model, nugget, sill, range_)

    try:
        parameters, _ = curve_fit(
            _model,
            lag,
            gamma,
            p0=start,
            sigma=1.0 / np.sqrt(pairs),
            bounds=(lower, upper),
            maxfev=20000,
        )
    except (RuntimeError, ValueError):
        return VariogramModel(model, *(float("nan"),) * 4)

    nugget, sill, range_ = (float(value) for value in parameters)
    predicted = _model(lag, nugget, sill, range_)
    residual = float(np.sum(pairs * (gamma - predicted) ** 2))
    total = float(np.sum(pairs * (gamma - np.average(gamma, weights=pairs)) ** 2))
    r_squared = 1.0 - residual / total if total > 0.0 else float("nan")
    return VariogramModel(
        model=model,
        nugget=nugget,
        sill=sill,
        range=range_,
        r_squared=r_squared,
    )


def sine_scan(
    times: np.ndarray,
    values: np.ndarray,
    periods: np.ndarray,
) -> SineScanResult:
    """Fit a sinusoid at each trial period and report its amplitude and significance.

    For each period ``P`` the model ``z(t) = c + a cos(2 pi t / P) + b sin(2 pi t / P)``
    is fitted by ordinary least squares.  The amplitude is ``sqrt(a^2 + b^2)``,
    the multiple correlation is ``R = sqrt(1 - SS_res / SS_tot)``, and the
    significance is the F-test of the two harmonic terms against the constant-only
    model, ``F = (R^2 / 2) / ((1 - R^2) / (N - 3))`` on ``(2, N - 3)`` degrees of
    freedom.

    This is the targeted question the periodogram cannot answer.  A periodogram
    peak says "some period near here fits"; the sine scan says "this period, the
    one Triton's rotation or Gaia's precession predicts, accounts for this much
    amplitude at this significance".  A physical period that is not on the
    periodogram's grid is still testable here.

    Parameters
    ----------
    times : np.ndarray
        Sample times, in the same unit as ``periods``.
    values : np.ndarray
        Sample values.  Non-finite pairs are dropped.
    periods : np.ndarray
        Trial periods, in the unit of ``times``.

    Returns
    -------
    SineScanResult
        NaN amplitude and p-value where the fit is undefined (too few samples,
        constant series, or a period that leaves the design matrix singular).
    """
    times, values = _clean_pair(times, values)
    periods = np.asarray(periods, dtype=float).ravel()
    n = int(times.size)

    amplitude = np.full(periods.size, np.nan)
    multiple_r = np.full(periods.size, np.nan)
    p_value = np.full(periods.size, np.nan)
    if n < 4 or periods.size == 0:
        return SineScanResult(periods, amplitude, multiple_r, p_value, n)

    centered = values - values.mean()
    total = float(np.dot(centered, centered))
    if total <= 0.0:
        return SineScanResult(periods, amplitude, multiple_r, p_value, n)

    for index, period in enumerate(periods):
        if not np.isfinite(period) or period <= 0.0:
            continue
        phase = 2.0 * np.pi * times / period
        design = np.column_stack([np.cos(phase), np.sin(phase)])
        coefficients, *_ = np.linalg.lstsq(design, centered, rcond=None)
        residual = centered - design @ coefficients
        explained = total - float(np.dot(residual, residual))
        if explained <= 0.0:
            # The fit explains nothing; R is zero and the F statistic is zero.
            amplitude[index] = float(np.hypot(*coefficients))
            multiple_r[index] = 0.0
            p_value[index] = 1.0
            continue

        r_squared = min(1.0, explained / total)
        dof = n - 3
        if dof <= 0:
            continue
        f_statistic = (r_squared / 2.0) / ((1.0 - r_squared) / dof)
        amplitude[index] = float(np.hypot(*coefficients))
        multiple_r[index] = float(np.sqrt(r_squared))
        p_value[index] = float(f_dist.sf(f_statistic, 2, dof))

    return SineScanResult(periods, amplitude, multiple_r, p_value, n)


def lomb_scargle_false_alarm(
    peak_power: float,
    n_samples: int,
    n_frequencies: int,
) -> float:
    """Approximate false-alarm probability of a Lomb-Scargle peak.

    The single-frequency false-alarm probability of normalized power ``z`` is
    ``(1 - z)^((N - 3) / 2)``; the probability that *some* frequency among ``M``
    independent trials reaches it is ``1 - (1 - p_single)^M``.  The trials are not
    independent - neighbouring frequencies are correlated - so this overstates
    the significance, which is the conservative direction for a claim that a peak
    is real.

    Parameters
    ----------
    peak_power : float
        Highest normalized power in the periodogram, in ``[0, 1]``.
    n_samples : int
        Number of samples the periodogram was computed from.
    n_frequencies : int
        Number of frequencies searched.

    Returns
    -------
    float
        The false-alarm probability, or NaN when it is undefined.
    """
    if not np.isfinite(peak_power) or n_samples < 4 or n_frequencies < 1:
        return float("nan")
    power = min(max(float(peak_power), 0.0), 1.0)
    single = (1.0 - power) ** ((n_samples - 3) / 2.0)
    return float(1.0 - (1.0 - single) ** n_frequencies)


# ---------------------------------------------------------------------------
# Pairwise helpers
# ---------------------------------------------------------------------------


def _clean_pair(times, values) -> tuple[np.ndarray, np.ndarray]:
    """Return the finite ``(times, values)`` pairs, sorted by time."""
    times = np.asarray(times, dtype=float).ravel()
    values = np.asarray(values, dtype=float).ravel()
    if times.size != values.size:
        raise ValueError(
            f"times and values must have matching lengths, got {times.size} and {values.size}."
        )
    finite = np.isfinite(times) & np.isfinite(values)
    times, values = times[finite], values[finite]
    order = np.argsort(times, kind="stable")
    return times[order], values[order]


def _pairwise_separations(times: np.ndarray) -> np.ndarray:
    """Return the absolute separation of every ordered pair, excluding self-pairs."""
    differences = np.abs(times[:, None] - times[None, :])
    return differences[~np.eye(times.size, dtype=bool)]


def _pairwise_products(times: np.ndarray, centered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(separations, products)`` for every ordered pair, excluding self-pairs."""
    mask = ~np.eye(times.size, dtype=bool)
    separations = np.abs(times[:, None] - times[None, :])[mask]
    products = np.outer(centered, centered)[mask]
    return separations, products


def _pairwise_squared_differences(
    times: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(separations, squared differences)`` for every ordered pair."""
    mask = ~np.eye(times.size, dtype=bool)
    separations = np.abs(times[:, None] - times[None, :])[mask]
    squared = (values[:, None] - values[None, :]) ** 2
    return separations, squared[mask]


def _extrapolate_nugget(lag: np.ndarray, semivariance: np.ndarray) -> float:
    """Extrapolate the semivariogram to zero lag from its first two bins.

    The nugget is the discontinuity at the origin: the variance a pair carries
    even at zero separation, which is measurement noise plus any structure
    shorter than the sampling.  It cannot be measured directly on an irregular
    series, so it is read off the line through the first two bins.
    """
    if lag.size < 2:
        return float("nan")
    slope = (semivariance[1] - semivariance[0]) / (lag[1] - lag[0])
    return float(semivariance[0] - slope * lag[0])


def _range_from_sill(lag: np.ndarray, semivariance: np.ndarray, sill: float) -> float:
    """Return the first lag at which the semivariance reaches 95% of the sill."""
    if lag.size == 0 or not np.isfinite(sill) or sill <= 0.0:
        return float("nan")
    reached = np.flatnonzero(semivariance >= 0.95 * sill)
    if reached.size == 0:
        return float("nan")
    return float(lag[reached[0]])


def _empty_autocorrelation() -> AutocorrelationResult:
    """Return an all-empty autocorrelation result."""
    empty = np.zeros(0, dtype=float)
    return AutocorrelationResult(
        lag=empty, correlation=empty, pairs=np.zeros(0, dtype=int), error=empty
    )


def _empty_semivariogram() -> SemivariogramResult:
    """Return an all-empty semivariogram result."""
    empty = np.zeros(0, dtype=float)
    return SemivariogramResult(
        lag=empty,
        semivariance=empty,
        pairs=np.zeros(0, dtype=int),
        sill=float("nan"),
        nugget=float("nan"),
        range=float("nan"),
    )
