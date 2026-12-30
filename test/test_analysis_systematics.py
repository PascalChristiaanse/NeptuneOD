"""Tests for the residual-systematics reductions.

The four reductions are pure functions over ``(times, values)``, so they are
tested against series whose answer is known analytically: an AR(1) process for
the autocorrelation, a linear trend for the semivariogram, and a planted sinusoid
for the sine scan.  A reduction that cannot recover a signal it was given cannot
be trusted to report the absence of one.
"""

import numpy as np
import pytest

from orbitdet.analysis.systematics import (
    VARIOGRAM_MODELS,
    VariogramModel,
    discrete_autocorrelation,
    fit_variogram_model,
    lag_bins,
    lomb_scargle_false_alarm,
    semivariogram,
    sine_scan,
    transit_series,
)


def ar1(n=400, rho=0.8, seed=0):
    """Return ``(times, values)`` for an AR(1) process on a regular grid."""
    rng = np.random.default_rng(seed)
    values = np.zeros(n)
    for index in range(1, n):
        values[index] = rho * values[index - 1] + rng.normal()
    return np.arange(n, dtype=float), values


class TestLagBins:
    def test_edges_are_ascending_and_span_the_separations(self):
        times = np.array([0.0, 1.0, 10.0, 100.0])

        edges = lag_bins(times, n_bins=6)

        assert edges.size == 7
        assert np.all(np.diff(edges) > 0.0)
        assert edges[0] == pytest.approx(1.0)
        assert edges[-1] == pytest.approx(100.0)

    def test_a_single_separation_yields_one_bin(self):
        times = np.array([0.0, 5.0])

        edges = lag_bins(times, n_bins=6)

        assert edges.size == 2
        assert edges[0] < 5.0 < edges[1]

    def test_too_few_samples_yields_no_edges(self):
        assert lag_bins(np.array([1.0]), n_bins=6).size == 0


class TestDiscreteAutocorrelation:
    def test_recovers_the_decay_of_an_ar1_process(self):
        # The estimator is the ordinary autocorrelation at each lag, so an AR(1)
        # with rho = 0.8 must decay as rho^k.  The bins are log-spaced, so the
        # comparison is against rho raised to the bin's mean lag.
        times, values = ar1(rho=0.8)

        result = discrete_autocorrelation(times, values, n_bins=8)

        expected = 0.8**result.lag
        np.testing.assert_allclose(result.correlation, expected, atol=0.12)

    def test_white_noise_is_uncorrelated(self):
        rng = np.random.default_rng(1)
        times = np.arange(500, dtype=float)

        result = discrete_autocorrelation(times, rng.normal(size=500), n_bins=6)

        assert np.all(np.abs(result.correlation) < 0.1)

    def test_the_error_shrinks_as_the_pair_count_grows(self):
        times, values = ar1()

        result = discrete_autocorrelation(times, values, n_bins=8)

        np.testing.assert_allclose(result.error, 1.0 / np.sqrt(result.pairs))

    def test_a_constant_series_has_no_correlation(self):
        times = np.arange(20, dtype=float)

        result = discrete_autocorrelation(times, np.ones(20), n_bins=4)

        assert result.lag.size == 0

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="matching lengths"):
            discrete_autocorrelation(np.arange(5.0), np.arange(4.0))


class TestSemivariogram:
    def test_a_linear_trend_grows_quadratically_with_lag(self):
        # A trend has no stationary mean, so the semivariance does not saturate:
        # for z = a t it is exactly 0.5 a^2 h^2 at lag h.  This is the property
        # that makes the semivariogram the right companion to the autocorrelation,
        # which would instead report a spurious correlation for the same series.
        times = np.arange(200, dtype=float)
        slope = 0.1
        values = slope * times

        result = semivariogram(times, values, n_bins=8)

        # The bin's semivariance is 0.5 a^2 <h^2> while its lag is <h>, and
        # <h^2> >= <h>^2, so the comparison is against the lag with a tolerance
        # that covers the bin's width.
        np.testing.assert_allclose(result.semivariance, 0.5 * slope**2 * result.lag**2, rtol=0.05)
        assert np.all(np.diff(result.semivariance) > 0.0)

    def test_white_noise_is_flat_at_the_sill(self):
        rng = np.random.default_rng(2)
        times = np.arange(500, dtype=float)

        result = semivariogram(times, rng.normal(size=500), n_bins=6)

        np.testing.assert_allclose(result.semivariance, result.sill, rtol=0.25)

    def test_the_nugget_is_the_zero_lag_intercept(self):
        # A series with white noise on top of a correlated part has a
        # discontinuity at the origin: the nugget is that noise variance.
        rng = np.random.default_rng(3)
        times = np.arange(400, dtype=float)
        correlated = np.convolve(rng.normal(size=400), np.ones(20) / 20.0, mode="same")
        values = correlated + rng.normal(scale=0.5, size=400)

        result = semivariogram(times, values, n_bins=10)

        assert result.nugget == pytest.approx(0.5**2, rel=0.5)

    def test_a_constant_series_has_no_sill(self):
        times = np.arange(20, dtype=float)

        result = semivariogram(times, np.ones(20), n_bins=4)

        assert result.sill == pytest.approx(0.0)
        assert np.all(result.semivariance == 0.0)


class TestFitVariogramModel:
    """The reference curve drawn over the binned semivariogram."""

    def test_recovers_a_planted_exponential_structure(self):
        # A series with a known correlation length has a semivariogram that
        # rises from the nugget to the sill over that range, so the fit must
        # recover the sill it was built with and a range of the right order.
        rng = np.random.default_rng(7)
        times = np.arange(600, dtype=float)
        values = np.convolve(rng.normal(size=600), np.ones(40) / 40.0, mode="same")
        result = semivariogram(times, values, n_bins=16)

        model = fit_variogram_model(result, model="exponential")

        assert model.model == "exponential"
        assert model.sill == pytest.approx(result.sill, rel=0.5)
        assert 1.0 < model.range < 200.0
        assert np.isfinite(model.r_squared)

    def test_the_curve_starts_at_the_nugget_and_approaches_the_sill(self):
        model = VariogramModel(
            model="exponential", nugget=2.0, sill=10.0, range=50.0, r_squared=0.9
        )

        curve = model.evaluate(np.array([0.0, 1e6]))

        assert curve[0] == pytest.approx(2.0)
        assert curve[1] == pytest.approx(10.0, rel=1e-6)

    def test_the_practical_range_is_where_the_curve_reaches_95_percent(self):
        # The range is defined the same way for the fit and the empirical curve,
        # so the two numbers in the annotation are comparable.  The exponential
        # model's standard parameterisation (``-3 h / a``) puts the 95% point at
        # ``1 - exp(-3) = 95.02%``, which is the convention the empirical range
        # also uses.
        model = VariogramModel(
            model="exponential", nugget=0.0, sill=100.0, range=30.0, r_squared=0.9
        )

        assert model.evaluate(np.array([30.0]))[0] == pytest.approx(95.0, rel=1e-3)

    def test_every_family_reaches_95_percent_at_the_range(self):
        # The three families are parameterised so the practical range means the
        # same thing in each, which is what makes the fitted range comparable to
        # the empirical one regardless of which family is configured.
        for family in VARIOGRAM_MODELS:
            model = VariogramModel(model=family, nugget=0.0, sill=100.0, range=30.0, r_squared=0.9)

            assert model.evaluate(np.array([30.0]))[0] == pytest.approx(95.0, rel=1e-3)

    def test_too_few_bins_yields_nan_parameters(self):
        result = semivariogram(np.arange(6.0), np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]), n_bins=2)

        model = fit_variogram_model(result)

        assert np.isnan(model.nugget)
        assert np.isnan(model.sill)
        assert np.isnan(model.range)

    def test_an_unknown_model_raises(self):
        result = semivariogram(np.arange(50.0), np.arange(50.0) % 3.0, n_bins=6)

        with pytest.raises(ValueError, match="Unknown variogram model"):
            fit_variogram_model(result, model="cubic")

    def test_a_white_series_fits_a_nugget_at_the_sill(self):
        # A white series is flat at the sill from the first bin, so the honest
        # fit is a nugget equal to the sill and no range to speak of.  The fit
        # must not invent structure to explain the scatter.
        rng = np.random.default_rng(8)
        result = semivariogram(np.arange(500.0), rng.normal(size=500), n_bins=10)

        model = fit_variogram_model(result)

        assert model.nugget == pytest.approx(result.sill, rel=0.5)


class TestSineScan:
    def test_recovers_a_planted_amplitude(self):
        rng = np.random.default_rng(4)
        times = np.arange(300, dtype=float)
        period = 12.0
        values = 3.0 * np.sin(2.0 * np.pi * times / period) + rng.normal(scale=0.5, size=300)

        result = sine_scan(times, values, np.array([period]))

        assert result.amplitude[0] == pytest.approx(3.0, rel=0.05)
        assert result.multiple_r[0] > 0.9
        assert result.p_value[0] < 1e-10

    def test_a_wrong_period_fits_far_worse(self):
        rng = np.random.default_rng(5)
        times = np.arange(300, dtype=float)
        values = 3.0 * np.sin(2.0 * np.pi * times / 12.0) + rng.normal(scale=0.5, size=300)

        result = sine_scan(times, values, np.array([12.0, 5.0]))

        assert result.amplitude[0] > 10.0 * result.amplitude[1]
        assert result.p_value[0] < result.p_value[1]

    def test_noise_gives_no_significant_period(self):
        rng = np.random.default_rng(6)
        times = np.arange(200, dtype=float)

        result = sine_scan(times, rng.normal(size=200), np.array([7.0, 11.0, 23.0]))

        assert np.all(result.p_value > 0.01)

    def test_a_constant_series_is_undefined(self):
        times = np.arange(50, dtype=float)

        result = sine_scan(times, np.ones(50), np.array([7.0]))

        assert np.isnan(result.amplitude[0])
        assert np.isnan(result.p_value[0])

    def test_too_few_samples_is_undefined(self):
        result = sine_scan(np.arange(3.0), np.array([1.0, 2.0, 3.0]), np.array([2.0]))

        assert result.n_samples == 3
        assert np.isnan(result.amplitude[0])


class TestTransitSeries:
    """The per-transit reduction the systematics diagnostics operate on."""

    def test_means_are_per_transit(self):
        # Two transits of two observations each, separated by an hour.
        epochs = np.array([0.0, 10.0, 3600.0, 3610.0])
        al = np.array([-1.0, 1.0, 9.0, 11.0])
        ac = np.array([-2.0, 2.0, -2.0, 2.0])

        series = transit_series(epochs, al, ac)

        assert series.n_transits == 2
        assert series.n_observations == 4
        np.testing.assert_allclose(series.mean_al, [0.0, 10.0])
        np.testing.assert_allclose(series.mean_ac, [0.0, 0.0])
        assert series.count.tolist() == [2, 2]

    def test_epochs_are_reported_in_days(self):
        epochs = np.array([0.0, 10.0, 86400.0, 86410.0])

        series = transit_series(epochs, np.zeros(4), np.zeros(4))

        np.testing.assert_allclose(series.epoch_days, [5.0 / 86400.0, 1.0 + 5.0 / 86400.0])

    def test_photometry_is_averaged_per_transit(self):
        epochs = np.array([0.0, 10.0, 3600.0, 3610.0])
        zeros = np.zeros(4)

        series = transit_series(
            epochs,
            zeros,
            zeros,
            g_mag=np.array([13.0, 13.0, 13.5, 13.5]),
            g_mag_reduced=np.array([-1.4, -1.4, -1.3, -1.3]),
            phase_angle=np.array([0.02, 0.02, 0.03, 0.03]),
        )

        np.testing.assert_allclose(series.g_mag, [13.0, 13.5])
        np.testing.assert_allclose(series.g_mag_reduced, [-1.4, -1.3])
        np.testing.assert_allclose(series.phase_angle, [0.02, 0.03])

    def test_omitted_photometry_is_nan(self):
        epochs = np.array([0.0, 10.0, 3600.0, 3610.0])

        series = transit_series(epochs, np.zeros(4), np.zeros(4))

        assert np.all(np.isnan(series.g_mag))
        assert np.all(np.isnan(series.g_mag_reduced))
        assert np.all(np.isnan(series.phase_angle))

    def test_photometry_stays_aligned_when_rows_are_dropped(self):
        # The middle row has no residual, so it is dropped before the transit
        # decomposition.  Its photometry must be dropped with it, or the
        # remaining rows would be paired with the wrong magnitudes.
        epochs = np.array([0.0, 10.0, 20.0, 3600.0])
        al = np.array([1.0, np.nan, 3.0, 5.0])
        ac = np.zeros(4)

        series = transit_series(epochs, al, ac, g_mag=np.array([13.0, 99.0, 13.2, 13.5]))

        # The first transit keeps rows 0 and 2 (mean 13.1), not the dropped 99.
        np.testing.assert_allclose(series.g_mag, [13.1, 13.5])

    def test_mismatched_photometry_length_raises(self):
        epochs = np.array([0.0, 10.0, 3600.0, 3610.0])

        with pytest.raises(ValueError, match="must align"):
            transit_series(epochs, np.zeros(4), np.zeros(4), g_mag=np.array([13.0]))


class TestLombScargleFalseAlarm:
    def test_a_strong_peak_is_unlikely_to_be_noise(self):
        assert lomb_scargle_false_alarm(0.5, 52, 100) < 1e-4

    def test_a_weak_peak_is_consistent_with_noise(self):
        assert lomb_scargle_false_alarm(0.05, 52, 100) > 0.5

    def test_the_probability_grows_with_the_number_of_trials(self):
        few = lomb_scargle_false_alarm(0.2, 52, 10)
        many = lomb_scargle_false_alarm(0.2, 52, 1000)

        assert many > few

    def test_the_probability_shrinks_with_more_samples(self):
        short = lomb_scargle_false_alarm(0.2, 20, 100)
        long = lomb_scargle_false_alarm(0.2, 200, 100)

        assert long < short

    def test_undefined_inputs_return_nan(self):
        assert np.isnan(lomb_scargle_false_alarm(np.nan, 52, 100))
        assert np.isnan(lomb_scargle_false_alarm(0.2, 3, 100))
        assert np.isnan(lomb_scargle_false_alarm(0.2, 52, 0))


class TestNamedPeriods:
    """The named periods the sine scan tests are resolved per body.

    The rotation entry is the observed body's own, so the same diagnostic asks a
    physically meaningful question of every body.  Testing Triton's 5.877 d
    rotation on Nereid's residuals would ask a question no physical effect could
    answer, and a wrong period is worse than no period.
    """

    def test_the_rotation_entry_is_the_targets_own(self):
        from orbitdet.analysis.periods import named_periods

        assert named_periods("Triton")[0] == ("Triton rotation", pytest.approx(5.877))
        assert named_periods("Nereid")[0] == ("Nereid rotation", pytest.approx(0.483))
        assert named_periods("Proteus")[0] == ("Proteus rotation", pytest.approx(1.1223))

    def test_the_observer_periods_are_the_same_for_every_body(self):
        from orbitdet.analysis.periods import named_periods

        observer = named_periods("Triton")[1:]
        assert observer == named_periods("Nereid")[1:]
        assert observer == named_periods("Proteus")[1:]
        assert [label for label, _ in observer] == [
            "Gaia spin",
            "Synodic month",
            "Gaia precession",
            "Annual",
        ]

    def test_an_unknown_body_omits_the_rotation_entry(self):
        from orbitdet.analysis.periods import named_periods

        periods = named_periods("Some Asteroid")

        assert [label for label, _ in periods] == [
            "Gaia spin",
            "Synodic month",
            "Gaia precession",
            "Annual",
        ]

    def test_no_target_yields_the_observer_periods_only(self):
        from orbitdet.analysis.periods import named_periods

        assert named_periods(None) == named_periods("Some Asteroid")

    def test_the_rotation_period_is_unknown_for_a_body_not_in_the_table(self):
        from orbitdet.analysis.periods import rotation_period_days

        assert rotation_period_days("Some Asteroid") is None
        assert rotation_period_days(None) is None
        assert rotation_period_days("Triton") == pytest.approx(5.877)
