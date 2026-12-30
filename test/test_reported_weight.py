"""Tests for the reported-uncertainty weighting strategy.

``ReportedWeight`` inverts the uncertainty the source itself publishes, read from
the standard frame's ``first_uncertainty`` / ``second_uncertainty`` columns.  It is
the only strategy that asks what the archive thinks its own errors are rather than
what the residuals say they are.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from orbitdet.observations.clustering import Cluster, ClusterList
from orbitdet.observations.weighting.strategies import ReportedWeight

ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)
MAS_TO_RAD = ARCSEC_TO_RAD / 1e3


def _make_obs_set(residuals, times):
    mock_times = [SimpleNamespace(to_float=lambda t=t: t) for t in times]
    return SimpleNamespace(
        residuals=np.asarray(residuals, dtype=float),
        observation_times=mock_times,
        observable_type=1,
    )


def _view(first, second):
    """A stand-in for ``SetView`` exposing only what the strategy reads."""
    columns = {
        "first_uncertainty": np.asarray(first, dtype=float),
        "second_uncertainty": np.asarray(second, dtype=float),
    }
    return SimpleNamespace(column=lambda name: columns[name])


def _groups(set_id, n):
    return ClusterList(
        [Cluster(indices=np.arange(n, dtype=int), cluster_id=set_id, level="set", layer=-1)]
    )


class TestReportedWeightConstruction:
    def test_defaults(self):
        strategy = ReportedWeight()
        assert strategy.covariance_mode == "diagonal"
        assert strategy.scale == 1.0

    def test_unknown_covariance_mode_is_rejected(self):
        with pytest.raises(ValueError, match="covariance_mode"):
            ReportedWeight(covariance_mode="full")

    def test_non_positive_scale_is_rejected(self):
        with pytest.raises(ValueError, match="scale"):
            ReportedWeight(scale=0.0)


class TestReportedWeightWeights:
    def test_weights_are_the_inverse_variance_of_the_reported_sigmas(self):
        residuals = np.array([[1e-6, 2e-6], [3e-6, 4e-6]])
        first = np.array([20.0, 40.0]) * MAS_TO_RAD
        second = np.array([50.0, 100.0]) * MAS_TO_RAD
        strategy = ReportedWeight()

        weights, df = strategy.compute_weights(
            _make_obs_set(residuals, [0.0, 60.0]),
            _groups("Gaia", 2),
            "Gaia",
            view=_view(first, second),
        )

        np.testing.assert_allclose(weights[0::2], 1.0 / first**2)
        np.testing.assert_allclose(weights[1::2], 1.0 / second**2)
        assert len(df) == 2
        assert set(df["strategy"]) == {"reported"}

    def test_scale_multiplies_the_sigmas(self):
        residuals = np.array([[1e-6, 2e-6]])
        first = np.array([20.0]) * MAS_TO_RAD
        second = np.array([50.0]) * MAS_TO_RAD
        obs_set = _make_obs_set(residuals, [0.0])
        groups = _groups("Gaia", 1)

        baseline, _ = ReportedWeight().compute_weights(
            obs_set, groups, "Gaia", view=_view(first, second)
        )
        scaled, _ = ReportedWeight(scale=2.0).compute_weights(
            obs_set, groups, "Gaia", view=_view(first, second)
        )

        np.testing.assert_allclose(scaled, baseline / 4.0)

    def test_missing_reported_sigma_falls_back_to_the_residual_rms(self):
        residuals = np.array([[1e-6, 2e-6], [3e-6, 4e-6]])
        first = np.array([20.0, np.nan]) * MAS_TO_RAD
        second = np.array([50.0, 100.0]) * MAS_TO_RAD

        weights, _ = ReportedWeight().compute_weights(
            _make_obs_set(residuals, [0.0, 60.0]),
            _groups("Gaia", 2),
            "Gaia",
            view=_view(first, second),
        )

        assert np.all(np.isfinite(weights))
        assert np.all(weights > 0.0)

    def test_no_view_falls_back_to_the_residual_rms(self):
        residuals = np.array([[1e-6, 2e-6], [3e-6, 4e-6]])
        weights, _ = ReportedWeight().compute_weights(
            _make_obs_set(residuals, [0.0, 60.0]), _groups("Gaia", 2), "Gaia", view=None
        )
        assert np.all(np.isfinite(weights))
        assert np.all(weights > 0.0)

    def test_min_sigma_floor_is_applied(self):
        residuals = np.array([[1e-6, 2e-6]])
        first = np.array([1e-9]) * MAS_TO_RAD
        second = np.array([1e-9]) * MAS_TO_RAD

        weights, _ = ReportedWeight().compute_weights(
            _make_obs_set(residuals, [0.0]),
            _groups("Gaia", 1),
            "Gaia",
            min_sigma_arcsec=0.01,
            view=_view(first, second),
        )

        floor = 0.01 * ARCSEC_TO_RAD
        np.testing.assert_allclose(weights, np.full(2, 1.0 / floor**2))
