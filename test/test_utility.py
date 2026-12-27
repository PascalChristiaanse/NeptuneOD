"""Tests for :func:`orbitdet.utility.parse_duration_to_seconds`.

The interpolator validation uses this to accept human-readable buffers such as
``"6 months"`` in the Hydra config, so the parsing must be strict (unknown
units and typos raise) and deterministic (month/year use mean Gregorian
lengths, independent of the calendar date).
"""

import pytest

from orbitdet.utility import parse_duration_to_seconds

SECONDS_PER_DAY = 86400.0
SECONDS_PER_MONTH = 2629746.0
SECONDS_PER_YEAR = 31556952.0


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("3600 s", 3600.0),
        ("3600s", 3600.0),
        ("60 min", 3600.0),
        ("1 h", 3600.0),
        ("12 h", 43200.0),
        ("1 day", SECONDS_PER_DAY),
        ("180 days", 180 * SECONDS_PER_DAY),
        ("2 weeks", 2 * 604800.0),
        ("6 months", 6 * SECONDS_PER_MONTH),
        ("6month", 6 * SECONDS_PER_MONTH),
        ("1 year", SECONDS_PER_YEAR),
        ("1.5 years", 1.5 * SECONDS_PER_YEAR),
        ("1 year 6 months", SECONDS_PER_YEAR + 6 * SECONDS_PER_MONTH),
        ("0 s", 0.0),
    ],
)
def test_parse_duration_strings(value, expected):
    assert parse_duration_to_seconds(value) == pytest.approx(expected)


@pytest.mark.parametrize("value", [3600, 3600.0, 0])
def test_parse_duration_numbers_are_seconds(value):
    assert parse_duration_to_seconds(value) == float(value)


@pytest.mark.parametrize("value", ["", "   ", "abc", "6 fortnights", "6 months extra"])
def test_parse_duration_rejects_bad_strings(value):
    with pytest.raises(ValueError):
        parse_duration_to_seconds(value)


def test_parse_duration_rejects_boolean():
    with pytest.raises(TypeError):
        parse_duration_to_seconds(True)


def test_parse_duration_rejects_unsupported_type():
    with pytest.raises(TypeError):
        parse_duration_to_seconds(None)


def test_history_to_array_splits_epochs_and_values():
    import numpy as np

    from orbitdet.utility import history_to_array

    history = {0.0: np.array([1.0, 2.0]), 10.0: np.array([3.0, 4.0])}
    epochs, values = history_to_array(history)

    assert np.array_equal(epochs, np.array([0.0, 10.0]))
    assert np.array_equal(values, np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_history_to_array_keeps_scalar_history_two_dimensional():
    import numpy as np

    from orbitdet.utility import history_to_array

    epochs, values = history_to_array({0.0: 1.0, 10.0: 2.0})

    assert np.array_equal(epochs, np.array([0.0, 10.0]))
    assert values.shape == (2, 1)


class _Settings:
    """Stand-in for ``SingleDependentVariableSaveSettings``.

    The real settings compare equal when they describe the same variable, which
    is how ``dependent_variable_columns`` finds the variable's slice.
    """

    def __init__(self, name: str):
        self.name = name

    def __eq__(self, other):
        return isinstance(other, _Settings) and other.name == self.name

    def __hash__(self):
        return hash(self.name)


class _Results:
    """The two attributes ``dependent_variable_columns`` reads."""

    def __init__(self, epochs, dependent_variables, settings):
        self.dependent_variable_history = dict(zip(epochs, dependent_variables))
        self.ordered_dependent_variable_settings = settings


def test_dependent_variable_columns_slices_the_named_variable():
    import numpy as np

    from orbitdet.utility import dependent_variable_columns

    epochs = np.array([0.0, 10.0, 20.0])
    first = np.zeros((3, 6))
    second = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    results = _Results(
        epochs,
        np.hstack([first, second]),
        {(0, 6): _Settings("keplerian_state"), (6, 2): _Settings("relative_position")},
    )

    read_epochs, values = dependent_variable_columns(results, _Settings("relative_position"))

    assert np.array_equal(read_epochs, epochs)
    assert np.array_equal(values, second)


def test_dependent_variable_columns_rejects_unknown_variable():
    import numpy as np
    import pytest

    from orbitdet.utility import dependent_variable_columns

    results = _Results(
        np.array([0.0]),
        np.ones((1, 3)),
        {(0, 3): _Settings("relative_position")},
    )

    with pytest.raises(ValueError, match="Dependent variable not found"):
        dependent_variable_columns(results, _Settings("relative_velocity"))
