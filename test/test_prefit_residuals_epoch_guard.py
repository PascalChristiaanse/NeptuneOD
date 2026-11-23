"""Tests for the epoch-window guard in ``scripts/prefit_residuals.py``.

The environment tabulates the observed body's interpolated SPICE ephemeris over
``[start_date, end_date]`` only, and outside that window the interpolator
extrapolates instead of raising.  The guard turns the resulting NaN deep inside
the light-time solver into a message naming the offending epochs.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prefit_residuals.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("prefit_residuals", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def _ctx(start: float, end: float) -> SimpleNamespace:
    return SimpleNamespace(start_epoch=start, end_epoch=end)


def _collection(epochs: list[float]) -> SimpleNamespace:
    return SimpleNamespace(concatenated_times=epochs)


def test_accepts_epochs_inside_window(module):
    module._check_epochs_within_window(_ctx(0.0, 100.0), _collection([0.0, 50.0, 100.0]))


def test_accepts_empty_collection(module):
    module._check_epochs_within_window(_ctx(0.0, 100.0), _collection([]))


def test_rejects_epochs_outside_window(module):
    with pytest.raises(ValueError) as excinfo:
        module._check_epochs_within_window(_ctx(0.0, 100.0), _collection([-10.0, 50.0, 200.0]))

    message = str(excinfo.value)
    assert "2 of 3 observation epoch(s)" in message
    assert "start_date/end_date" in message
