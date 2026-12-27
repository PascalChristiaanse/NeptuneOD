"""Tests for the global weight calibration.

The calibration factor is ``sqrt(chi2 / dof)``: a scheme whose sigmas are off by a
common factor ``s`` reports ``chi2 / nu ~ 1 / s^2``, so multiplying every sigma by
``s`` calibrates it.  One pass is enough because the refit's ``chi2 / nu`` is
``~1`` by construction.

The access layer is faked rather than built from a real Tudat collection: what is
under test is the scoping and the quadratic form, not Tudat's serialization.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from orbitdet.analysis import weight_calibration
from orbitdet.analysis.weight_calibration import calibration_factor, chi2_and_dof, chi2_by_set


class _FakeOutput:
    """Stand-in for an ``EstimationOutput`` carrying only what the module reads."""

    def __init__(self, residuals, n_parameters):
        self.final_residuals = np.asarray(residuals, dtype=float).ravel()
        self.final_parameters = np.zeros(n_parameters)


class _FakeSet:
    """Stand-in for a ``SingleObservationSet``."""

    def __init__(self, residuals, times):
        self._residuals = np.asarray(residuals, dtype=float)
        self.observation_times = [float(t) for t in times]
        self.number_of_observables = self._residuals.shape[0]

    def set_residuals(self, residuals):
        self._residuals = np.asarray(residuals, dtype=float)


class _FakeCollection:
    def __init__(self, sets):
        self._sets = list(sets)

    def get_single_observation_sets(self):
        return self._sets


class _FakeAccess:
    """The slice of ``ObservationAccess`` the calibration reads."""

    def __init__(self, frame, sets, residuals, weight_matrix):
        self.frame = frame
        self._sets = sets
        self._residuals = residuals
        self._weight_matrix = weight_matrix

    def observation_set(self, index):
        return self._sets[index]

    def residuals(self, index):
        return self._residuals

    def weight_matrix(self, index):
        return self._weight_matrix


@pytest.fixture
def fake_access(monkeypatch):
    """Install a fake access layer built from the given residuals and weights."""

    def install(residuals, weight_matrix, n_parameters, *, rejected=None):
        residuals = np.asarray(residuals, dtype=float)
        n_obs = residuals.shape[0]
        frame = pd.DataFrame(
            {
                "epoch_tdb": np.arange(n_obs, dtype=float),
                "set_index": np.zeros(n_obs, dtype=int),
                "rejected": np.zeros(n_obs, dtype=bool)
                if rejected is None
                else np.asarray(rejected, dtype=bool),
            }
        )
        observation_set = _FakeSet(residuals, np.arange(n_obs, dtype=float))
        access = _FakeAccess(frame, [observation_set], residuals.ravel(), weight_matrix)
        monkeypatch.setattr(
            weight_calibration, "ObservationAccess", SimpleNamespace(build=lambda *a: access)
        )
        return _FakeOutput(residuals, n_parameters), _FakeCollection([observation_set]), frame

    return install


def test_calibration_factor_is_the_square_root_of_the_reduced_chi_squared(fake_access):
    """Residuals of 2 sigma on every component give chi2/nu = 4 and a factor of 2."""
    residuals = np.array([[2.0, 2.0], [2.0, 2.0]])
    output, observations, frame = fake_access(residuals, np.eye(4), n_parameters=0)

    chi_squared, dof = chi2_and_dof(output, observations, frame)

    assert dof == 4
    assert chi_squared == pytest.approx(16.0)
    assert calibration_factor(output, observations, frame) == pytest.approx(2.0)


def test_a_calibrated_fit_needs_no_rescaling(fake_access):
    """Residuals of exactly one sigma give chi2/nu = 1 and a factor of 1."""
    residuals = np.array([[1.0, 1.0], [1.0, 1.0]])
    output, observations, frame = fake_access(residuals, np.eye(4), n_parameters=0)

    assert calibration_factor(output, observations, frame) == pytest.approx(1.0)


def test_the_quadratic_form_uses_the_off_diagonal_terms(fake_access):
    """A correlated weight matrix gives a different chi2 than the marginal sum.

    This is why the calibration reads the matrix rather than the per-row sigmas:
    the Gaia schemes' weights are block-diagonal within a transit, so a
    componentwise ``sum (r / sigma)^2`` would ignore the correlation.
    """
    residuals = np.array([[1.0, 1.0]])
    correlated = np.array([[2.0, 1.0], [1.0, 2.0]])
    output, observations, frame = fake_access(residuals, correlated, n_parameters=0)

    chi_squared, _ = chi2_and_dof(output, observations, frame)

    # r^T W r = 1*2 + 2*1*1*1 + 1*2 = 6, versus 4 for the diagonal alone.
    assert chi_squared == pytest.approx(6.0)


def test_rejected_rows_are_excluded(fake_access):
    """A rejected row contributes neither chi2 nor degrees of freedom."""
    residuals = np.array([[1.0, 1.0], [5.0, 5.0]])
    output, observations, frame = fake_access(
        residuals, np.eye(4), n_parameters=0, rejected=[False, True]
    )

    chi_squared, dof = chi2_and_dof(output, observations, frame)

    assert dof == 2
    assert chi_squared == pytest.approx(2.0)


def test_non_positive_dof_gives_nan(fake_access):
    residuals = np.array([[1.0, 1.0]])
    output, observations, frame = fake_access(residuals, np.eye(2), n_parameters=5)

    assert np.isnan(calibration_factor(output, observations, frame))


def test_chi2_by_set_splits_the_quadratic_form_per_set(fake_access):
    """The per-set split must sum to the pooled chi-squared."""
    residuals = np.array([[1.0, 1.0], [2.0, 2.0]])
    output, observations, frame = fake_access(residuals, np.eye(4), n_parameters=0)

    chi2_per_set, n_per_set = chi2_by_set(output, observations, frame)

    assert chi2_per_set == {0: pytest.approx(10.0)}
    assert n_per_set == {0: 2}
    assert sum(chi2_per_set.values()) == pytest.approx(chi2_and_dof(output, observations, frame)[0])


def test_chi2_by_set_omits_a_set_with_no_scored_row(fake_access):
    """A fully rejected set contributes no entry, so a caller cannot double count it."""
    residuals = np.array([[1.0, 1.0], [2.0, 2.0]])
    output, observations, frame = fake_access(
        residuals, np.eye(4), n_parameters=0, rejected=[True, True]
    )

    chi2_per_set, n_per_set = chi2_by_set(output, observations, frame)

    assert chi2_per_set == {}
    assert n_per_set == {}
