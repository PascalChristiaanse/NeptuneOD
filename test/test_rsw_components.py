"""Tests for the vectorised RSW decomposition.

``compute_rsw_components`` reads the saved histories as flat arrays and builds
the RSW basis with numpy, instead of walking a per-epoch dictionary.  These
tests pin the result against the per-epoch definition it replaced, using a
minimal stand-in for a ``SimulationResults`` object.
"""

from __future__ import annotations

import numpy as np
import pytest
from tudatpy.astro import frame_conversion as fc

from orbitdet.visualization.RSW_distance import (
    _datetimes_to_seconds_since_j2000,
    compute_rsw_components,
)


class _Settings:
    """Stand-in for ``SingleDependentVariableSaveSettings``.

    The real settings compare equal when they describe the same variable, which
    is how ``compute_rsw_components`` finds the variable's slice.
    """

    def __init__(self, name: str):
        self.name = name

    def __eq__(self, other):
        return isinstance(other, _Settings) and other.name == self.name

    def __hash__(self):
        return hash(self.name)


class _Results:
    """The two attributes ``compute_rsw_components`` reads."""

    def __init__(self, epochs, states, dependent_variables, settings):
        self.state_history = dict(zip(epochs, states))
        self.dependent_variable_history = dict(zip(epochs, dependent_variables))
        self.ordered_dependent_variable_settings = settings


def _circular_orbit(n_epochs: int, radius: float = 3.0e8, speed: float = 4.0e3):
    """A circular orbit in the xy-plane, sampled at *n_epochs* epochs."""
    epochs = np.linspace(0.0, 1.0e6, n_epochs)
    angle = speed / radius * epochs
    position = np.column_stack(
        [radius * np.cos(angle), radius * np.sin(angle), np.zeros_like(angle)]
    )
    velocity = np.column_stack(
        [-speed * np.sin(angle), speed * np.cos(angle), np.zeros_like(angle)]
    )
    return epochs, np.column_stack([position, velocity])


def _reference_components(states, relative_positions):
    """The per-epoch definition the vectorised version must reproduce."""
    return np.array(
        [
            fc.inertial_to_rsw_rotation_matrix(state) @ relative_position
            for state, relative_position in zip(states, relative_positions)
        ]
    )


def test_matches_per_epoch_rotation():
    epochs, states = _circular_orbit(500)
    relative_positions = np.column_stack(
        [np.linspace(1.0, 2.0, 500), np.linspace(-3.0, 3.0, 500), np.full(500, 0.5)]
    )
    settings = {(0, 3): _Settings("relative_position")}
    results = _Results(epochs, states, relative_positions, settings)

    times, components, norm = compute_rsw_components(results, _Settings("relative_position"))

    expected = _reference_components(states, relative_positions)
    np.testing.assert_allclose(components, expected, atol=1e-9)
    np.testing.assert_allclose(norm, np.linalg.norm(expected, axis=1), atol=1e-9)
    # The returned index is second-resolution, so the round trip is exact only
    # to within a second.
    np.testing.assert_allclose(_datetimes_to_seconds_since_j2000(times), epochs, atol=1.0)


def test_reads_the_slice_named_by_the_settings_key():
    """A variable that is not first in the flattened vector must be sliced out."""
    epochs, states = _circular_orbit(50)
    first = np.zeros((50, 6))
    second = np.column_stack([np.full(50, 7.0), np.full(50, -2.0), np.full(50, 1.0)])
    settings = {(0, 6): _Settings("keplerian_state"), (6, 3): _Settings("relative_position")}
    results = _Results(epochs, states, np.hstack([first, second]), settings)

    _, components, _ = compute_rsw_components(results, _Settings("relative_position"))

    np.testing.assert_allclose(components, _reference_components(states, second), atol=1e-9)


def test_degenerate_state_yields_nan_row():
    epochs, states = _circular_orbit(10)
    states[4, 3:] = 0.0  # velocity parallel to (zero) position: no RSW frame
    relative_positions = np.ones((10, 3))
    results = _Results(epochs, states, relative_positions, {(0, 3): _Settings("relative_position")})

    with pytest.warns(UserWarning, match="position and velocity are parallel"):
        _, components, norm = compute_rsw_components(results, _Settings("relative_position"))

    assert np.isnan(components[4]).all()
    assert np.isnan(norm[4])
    assert np.isfinite(np.delete(components, 4, axis=0)).all()


def test_unknown_dependent_variable_raises():
    epochs, states = _circular_orbit(10)
    results = _Results(epochs, states, np.ones((10, 3)), {(0, 3): _Settings("relative_position")})

    with pytest.raises(ValueError, match="Dependent variable not found"):
        compute_rsw_components(results, _Settings("relative_velocity"))


def test_mismatched_epochs_raise():
    epochs, states = _circular_orbit(10)
    results = _Results(epochs, states, np.ones((10, 3)), {(0, 3): _Settings("relative_position")})
    results.state_history = dict(zip(epochs + 1.0, states))

    with pytest.raises(ValueError, match="do not share the same epochs"):
        compute_rsw_components(results, _Settings("relative_position"))
