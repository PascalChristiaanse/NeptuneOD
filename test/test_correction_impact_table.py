"""Tests for the ``CorrectionImpactTable`` producer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from orbitdet.analysis.tables import CorrectionImpactTable
from orbitdet.analysis.tables.latex import AATableWriter

MAS = np.rad2deg(1.0) * 3600.0 * 1e3


def _frame(n=4, equinox="B1950", kind="ra_dec"):
    """A minimal standard frame with both sides of the reorientation."""
    first = np.linspace(0.1, 0.4, n)
    second = np.linspace(-0.2, 0.2, n)
    return pd.DataFrame(
        {
            "coordinate_kind": [kind] * n,
            "original_equinox": [equinox] * n,
            "data_source": ["nsdb"] * n,
            "first_value": first,
            "second_value": second,
            # A constant 1 mas shift in each component, which is what the
            # reorientation applied.
            "ra_rad": first + 1.0 / MAS,
            "dec_rad": second - 1.0 / MAS,
        }
    )


def _ledger(positions, correction, first, second):
    return pd.DataFrame(
        {
            "row_index": positions,
            "correction": [correction] * len(positions),
            "d_first_rad": first,
            "d_second_rad": second,
        }
    )


def test_frame_correction_is_measured_from_the_frame():
    """The reorientation shift is the difference of the two coordinate pairs."""
    table = CorrectionImpactTable(_frame(), to_unit="mas")._build()
    row = table[table["correction"] == "Precession to J2000"].iloc[0]

    assert bool(row["applied"])
    assert row["n"] == 4
    assert row["mean_first"] == pytest.approx(1.0, abs=1e-6)
    assert row["mean_second"] == pytest.approx(-1.0, abs=1e-6)
    assert row["max_abs"] == pytest.approx(np.sqrt(2.0), abs=1e-6)


def test_unapplied_corrections_are_not_zero():
    """A correction with no vector is reported as not applied, not as zero."""
    table = CorrectionImpactTable(_frame(), to_unit="mas")._build()
    row = table[table["correction"] == "Stellar aberration"].iloc[0]

    assert not bool(row["applied"])
    assert row["n"] == 0
    assert np.isnan(row["mean_first"])


def test_ledger_correction_is_read_by_row_index():
    """A ledger correction is joined to the frame by row position."""
    ledger = _ledger([0, 2], "gnomonic", [2.0 / MAS, 4.0 / MAS], [0.0, 0.0])
    table = CorrectionImpactTable(_frame(), ledger=ledger, to_unit="mas")._build()
    row = table[table["correction"] == "Gnomonic inverse"].iloc[0]

    assert bool(row["applied"])
    assert row["n"] == 2
    assert row["mean_first"] == pytest.approx(3.0, abs=1e-6)
    assert row["rms_first"] == pytest.approx(np.sqrt(10.0), abs=1e-6)


def test_corrections_are_split_by_provenance():
    """A correction scoped on an equinox is not averaged across equinoxes."""
    frame = pd.concat(
        [_frame(2, equinox="B1950"), _frame(2, equinox="J2000")], ignore_index=True
    )
    # Only the B1950 half was reoriented; the J2000 half is a no-op.
    frame.loc[2:, "ra_rad"] = frame.loc[2:, "first_value"]
    frame.loc[2:, "dec_rad"] = frame.loc[2:, "second_value"]

    table = CorrectionImpactTable(frame, to_unit="mas")._build()
    rows = table[table["correction"] == "Precession to J2000"]

    assert list(rows["group"]) == ["B1950", "J2000"]
    assert rows.iloc[0]["mean_first"] == pytest.approx(1.0, abs=1e-6)
    assert rows.iloc[1]["mean_first"] == pytest.approx(0.0, abs=1e-6)


def test_delta_rms_is_the_change_from_removing_the_correction():
    """``delta_rms`` is the pooled RMS after minus before, in the reporting unit."""
    frame = _frame(2)
    ledger = _ledger([0, 1], "gnomonic", [1.0 / MAS, 1.0 / MAS], [0.0, 0.0])

    residuals = pd.DataFrame(
        {
            "residual_first_rad": np.array([1.0 / MAS, 1.0 / MAS]),
            "residual_second_rad": np.array([0.0, 0.0]),
        }
    )
    access = _Access(residuals)

    table = CorrectionImpactTable(frame, ledger=ledger, access=access, to_unit="mas")._build()
    row = table[table["correction"] == "Gnomonic inverse"].iloc[0]

    # The RMS is pooled over both components, so a 1 mas residual in the first
    # component alone is 1/sqrt(2) mas pooled.  Removing the correction leaves
    # zero, hence the change is -1/sqrt(2).
    assert row["delta_rms"] == pytest.approx(-1.0 / np.sqrt(2.0), abs=1e-6)


def test_toggle_formatter_renders_a_dash_for_unapplied():
    """The ``toggle`` format is what turns ``applied = False`` into ``--``."""
    table = CorrectionImpactTable(_frame(), to_unit="mas")._build()
    writer = AATableWriter(
        caption="Test.",
        formats={"applied": "toggle"},
        columns=["correction", "applied"],
    )
    rendered = writer.render(table)

    assert r"\checkmark" in rendered
    assert "--" in rendered


class _Access:
    """Stand-in for ``ObservationAccess``: the producer only reads ``frame``."""

    def __init__(self, frame: pd.DataFrame):
        self.frame = frame
