"""Weighting-scheme sensitivity table.

One row per weighting strategy, describing how well that strategy's fit explains
the observations it weighted.  The study asks whether the choice of weighting
changes the solution, so the metrics are all read from the *same* residuals the
fit produced - nothing is recomputed against a different model.  ``select``
scopes the scored rows to one observatory, so the same producer serves the
ground-based, Gaia and Voyager 2 studies.

Why these metrics
-----------------
``rms``
    The plain residual RMS.  It is the scale of the misfit in arcseconds, and it
    is the only metric here that does not depend on the weights at all, so it is
    the one that says whether a strategy actually fitted the data better.
``rms_z``
    The RMS of the whitened residuals ``z = L^T r``, with ``L`` the Cholesky
    factor of the applied weight matrix.  Under correct weighting ``Cov(z) = I``,
    so this has expectation 1 and is the direct measure of whether the assigned
    sigmas match the scatter.  It equals ``sqrt(chi2 / 2N)`` exactly, so it
    carries the same information as ``reduced_chi2`` in a form that does not
    depend on ``p``.  Whitening rather than dividing by the marginal sigma is
    what makes that identity hold for a correlated scheme: the marginal
    normalization leaves the within-pass correlation in and reports a smaller
    number.
``reduced_chi2``
    ``chi2 / (2 N - p)`` with ``chi2 = r^T W r``.  This is the metric the
    weighting scheme is *supposed* to control: a scheme that assigns honest
    sigmas gives ``~1``.  A scheme that assigns sigmas from the residuals
    themselves (``id``, ``timeframe``) drives it toward 1 by construction, which
    is why it is reported next to the plain RMS rather than instead of it.
``sigma_correction``
    ``sqrt(reduced_chi2)``, the factor to multiply the assigned sigmas by to
    calibrate the fit.  ``chi2`` is quadratic in the residuals, so a scale error
    ``k`` in the sigmas enters as ``k^2`` and the correction is the square root.
    A value below 1 means the assigned sigmas are too large and must be shrunk.
``p_underweighted`` / ``p_overweighted``
    The two tail probabilities of the chi-squared distribution with ``2 N - p``
    degrees of freedom, evaluated at the observed ``chi2``.  Under correct
    weighting ``chi2`` is a draw from that distribution, so a small
    ``p_underweighted`` says the fit is better than the weights allow (sigmas too
    large) and a small ``p_overweighted`` says it is worse (sigmas too small).
    They sum to 1 and are not independent evidence; report the one that matches
    the direction of the deviation.
``mean_residual``
    The mean of the normalized residuals ``r / sigma``, per component.  A
    weighting scheme cannot remove a systematic offset, so a non-zero mean says
    the misfit is structured rather than random - which is exactly what a
    weighting choice cannot fix and a reader should not mistake for one.  This
    one stays marginal on purpose: a mean is a per-axis statement, and whitening
    mixes the axes, so a whitened mean would not be attributable to a component.
``ljung_box``
    The Ljung-Box Q statistic on the *whitened* residuals, pooled over all scored
    observations in epoch order.  It tests whether the residuals are white: a
    weighting scheme that inflates sigmas to absorb correlated error will pass
    the chi-squared test and fail this one.  That is the whole point of reporting
    it - it is the metric that distinguishes "the sigmas are honest" from "the
    sigmas were tuned until chi2 looked right".

    The series must be whitened, not ``r / sigma``.  A scheme whose weight matrix
    is correlated within a pass - ``fixed_components``, and the Gaia
    ``fixed_scan_components`` - leaves that correlation in the marginal series,
    so the test rejects a correctly weighted set essentially every time.  On a
    simulated set drawn from such a scheme's own covariance the marginal series
    rejects at the 5% level with probability 1.00, against the nominal 0.05;
    whitening restores it to 0.05.  Without the whitening the statistic measures
    the scheme's correlation structure rather than the fit.

    The whitened *vector* is not unique - any rotation of it is equally valid -
    so ``Q`` depends on the factorisation chosen, and the value is not comparable
    between schemes with different correlation structures.  The *test* is
    unaffected: both the Cholesky and the symmetric factor give a correctly sized
    test at the nominal level.  Read the p-value as a per-scheme verdict on
    whiteness, not ``Q`` as a quantity to rank schemes by.

Where the residuals come from
-----------------------------
:attr:`~tudatpy.estimation.estimation_analysis.EstimationOutput.final_residuals`
holds the best iteration's residuals in the observation order the estimator used.
They are written back onto the filtered collection with
:meth:`~tudatpy.estimation.observations.SingleObservationSet.set_residuals`, so
the access layer can pair each residual with the weight the strategy applied to
it.  The weights are read from the collection, never recomputed: the collection
the estimation stage saved already carries them.

Scope
-----
Only ground-based observations are scored.  The Gaia and Voyager 2 sets keep the
fixed weighting the final ephemeris uses, so they are identical across the three
fits and would only dilute the comparison.  ``select`` in the table config is the
pandas query that scopes the rows.

Example
-------
::

    from orbitdet.analysis.tables import WeightingSensitivityTable

    table = WeightingSensitivityTable(
        {"id": output_a, "timeframe": output_b},
        observations=collection,
        standard_frame=frame,
        select="data_source == 'nsdb'",
    )
    frame = table._build()
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.frames import analysis_frame
from orbitdet.analysis.statistics import DEFAULT_LJUNG_BOX_LAGS, ljung_box
from orbitdet.analysis.tables.base import Table
from orbitdet.analysis.weight_calibration import (
    chi2_and_dof,
    whitened_residuals,
    write_residuals,
)

if TYPE_CHECKING:  # pragma: no cover - import for annotations only
    from tudatpy.estimation import estimation_analysis as est_an
    from tudatpy.estimation import observations as obs

__all__ = [
    "WeightingSensitivityTable",
    "build_weighting_sensitivity_frame",
]

#: Column order of the produced dataframe.
COLUMNS: tuple[str, ...] = (
    "strategy",
    "n_observations",
    "n_parameters",
    "rms",
    "rms_z",
    "chi2",
    "reduced_chi2",
    "sigma_correction",
    "p_underweighted",
    "p_overweighted",
    "mean_residual_first",
    "mean_residual_second",
    "ljung_box",
    "ljung_box_p",
)

#: Radians per arcsecond, for reporting the RMS in the unit astrometry uses.
_ARCSEC_TO_RAD = np.deg2rad(1.0 / 3600.0)


class WeightingSensitivityTable(Table):
    """Per-strategy goodness-of-fit metrics for a weighting sensitivity study.

    Parameters
    ----------
    outputs : Mapping[str, est_an.EstimationOutput]
        Strategy label to estimation output, in the order the rows should appear.
    collections : Mapping[str, obs.ObservationCollection]
        Strategy label to the *filtered* collection that fit was run against - the
        one the estimation stage saved after outlier rejection.  Each fit rejects
        a different set of rows, so each has its own collection and its residuals
        only align with that one.  Its sets carry the applied weights.
    standard_frame : pd.DataFrame
        The standard frame the collections were built from.  Supplies the
        provenance columns ``select`` queries.
    select : str, optional
        A pandas query scoping the scored rows.  Defaults to every row.
    labels : Mapping[str, str], optional
        Display label per strategy key.  A key with no entry is shown as-is.
    lags : int
        Lags for the Ljung-Box test.
    name : str, optional
        Base name for the published files.
    writers : Mapping[str, LatexTableWriter], optional
        LaTeX renderers keyed by style name.
    """

    def __init__(
        self,
        outputs: Mapping[str, est_an.EstimationOutput],
        collections: Mapping[str, obs.ObservationCollection],
        standard_frame: pd.DataFrame,
        select: str | None = None,
        labels: Mapping[str, str] | None = None,
        lags: int = DEFAULT_LJUNG_BOX_LAGS,
        name: str = "weighting_sensitivity",
        writers=None,
    ):
        super().__init__(name=name, writers=writers)
        self.outputs = dict(outputs)
        self.collections = dict(collections)
        self.standard_frame = standard_frame
        self.select = select
        self.labels = dict(labels or {})
        self.lags = int(lags)

    def _build(self) -> pd.DataFrame:
        return build_weighting_sensitivity_frame(
            self.outputs,
            self.collections,
            self.standard_frame,
            select=self.select,
            labels=self.labels,
            lags=self.lags,
        )


def build_weighting_sensitivity_frame(
    outputs: Mapping[str, est_an.EstimationOutput],
    collections: Mapping[str, obs.ObservationCollection],
    standard_frame: pd.DataFrame,
    select: str | None = None,
    labels: Mapping[str, str] | None = None,
    lags: int = DEFAULT_LJUNG_BOX_LAGS,
) -> pd.DataFrame:
    """Build the per-strategy sensitivity dataframe.

    Parameters
    ----------
    outputs : Mapping[str, est_an.EstimationOutput]
        Strategy label to estimation output, in row order.
    collections : Mapping[str, obs.ObservationCollection]
        Strategy label to the filtered collection that fit was run against.
    standard_frame : pd.DataFrame
        The standard frame the collections were built from.
    select : str, optional
        A pandas query scoping the scored rows.
    labels : Mapping[str, str], optional
        Display label per strategy key.
    lags : int
        Lags for the Ljung-Box test.

    Returns
    -------
    pd.DataFrame
        One row per strategy, with the columns listed in :data:`COLUMNS`.
    """
    labels = dict(labels or {})
    rows = [
        _row_for(
            labels.get(key, key),
            output,
            collections[key],
            standard_frame,
            select=select,
            lags=lags,
        )
        for key, output in outputs.items()
    ]
    return pd.DataFrame(rows, columns=list(COLUMNS))


def _row_for(
    label: str,
    output: est_an.EstimationOutput,
    observations: obs.ObservationCollection,
    standard_frame: pd.DataFrame,
    *,
    select: str | None,
    lags: int,
) -> dict:
    """Return one strategy's row of the sensitivity table."""
    frame = _scored_frame(output, observations, standard_frame, select=select)

    n_parameters = int(np.asarray(output.final_parameters, dtype=float).size)
    n_observations = len(frame)

    residual_first = frame["residual_first_rad"].to_numpy("float64")
    residual_second = frame["residual_second_rad"].to_numpy("float64")

    # ``chi2`` is the exact ``r^T W r``.  A componentwise ``sum (r / sigma)^2``
    # only equals it when the weights are diagonal: the Gaia schemes carry
    # block-diagonal transit covariances, where the marginal sigmas ignore the
    # intra-transit correlations and under-report the quadratic form by orders
    # of magnitude.
    chi_squared, dof = chi2_and_dof(output, observations, standard_frame, select=select)

    # The Ljung-Box test needs the series in epoch order.  It must be the
    # *whitened* residuals, not ``r / sigma``: a scheme whose weight matrix is
    # correlated within a pass leaves that correlation in the marginal series, so
    # the test would reject a correctly weighted set every time.  Whitening
    # removes it, which is what makes the statistic a statement about the fit
    # rather than about the scheme's correlation structure.
    whitened = whitened_residuals(output, observations, standard_frame, select=select)
    q, p = ljung_box(whitened, lags)

    # ``chi2`` is a sum of ``dof`` squared whitened residuals, so under the null
    # hypothesis that the assigned sigmas are correct it is a draw from a
    # chi-squared distribution with ``dof`` degrees of freedom.  The two tail
    # probabilities below are that distribution evaluated at the observed value:
    # the lower tail is the evidence that the sigmas are too large (the fit is
    # better than the weights allow), the upper tail the evidence that they are
    # too small.
    reduced = chi_squared / dof if dof > 0 else np.nan
    p_under = float(chi2_dist.cdf(chi_squared, dof)) if dof > 0 else np.nan
    p_over = float(chi2_dist.sf(chi_squared, dof)) if dof > 0 else np.nan

    return {
        "strategy": label,
        "n_observations": n_observations,
        "n_parameters": n_parameters,
        "rms": _rms(np.concatenate([residual_first, residual_second])) / _ARCSEC_TO_RAD,
        "rms_z": _rms(whitened),
        "chi2": chi_squared,
        "reduced_chi2": reduced,
        # The factor to multiply the assigned sigmas by to calibrate the fit.
        # ``chi2`` is quadratic in the residuals, so a scale error ``k`` in the
        # sigmas enters as ``k^2`` and the correction is the square root of the
        # reduced chi-squared.
        "sigma_correction": float(np.sqrt(reduced)) if dof > 0 else np.nan,
        "p_underweighted": p_under,
        "p_overweighted": p_over,
        "mean_residual_first": float(np.nanmean(frame["z_first"].to_numpy("float64"))),
        "mean_residual_second": float(np.nanmean(frame["z_second"].to_numpy("float64"))),
        "ljung_box": q,
        "ljung_box_p": p,
    }


def _scored_frame(
    output: est_an.EstimationOutput,
    observations: obs.ObservationCollection,
    standard_frame: pd.DataFrame,
    *,
    select: str | None,
) -> pd.DataFrame:
    """Return the analysis frame for the rows this table scores.

    The residuals are written back onto the collection first, because the
    collection the estimation stage saved carries the *pre-fit* residuals: the
    estimator's own are only in the output.  Writing them back is what lets the
    access layer pair each post-fit residual with the weight the strategy
    applied to it.
    """
    write_residuals(observations, output)

    access = ObservationAccess.build(observations, standard_frame)
    frame = analysis_frame(access, unit=None, scan=False, normalized=True)
    frame = frame.loc[~frame["rejected"].astype(bool)]

    if select:
        frame = frame.query(select)

    return frame.loc[np.isfinite(frame["z_first"]) & np.isfinite(frame["z_second"])]


def _rms(values: np.ndarray) -> float:
    """Return the root-mean-square of the finite entries."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.sqrt(np.mean(values**2)))
