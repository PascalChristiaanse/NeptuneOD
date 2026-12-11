"""Tests for the ``PrefitResidualSummaryTable`` producer."""

from __future__ import annotations

import numpy as np
import pytest
import tudatpy.estimation.observable_models_setup as settings
import tudatpy.estimation.observations as obs
from tudatpy.estimation.observable_models_setup import links

from orbitdet.analysis import ObservationAccess
from orbitdet.analysis.tables import PrefitResidualSummaryTable, component_labels
from orbitdet.preprocessing.schema import OBSERVATION_SET_INDEX_COLUMN, build_frame

ARCSEC = np.rad2deg(1.0) * 3600.0


def _record(epoch, source_set_id, reference, coordinate_kind="ra_dec", observation_type="absolute"):
    return {
        "observed_object": "Triton",
        "observatory_code": "673",
        "data_source": "nsdb",
        "source_set_id": source_set_id,
        "reference": reference,
        "observation_type": observation_type,
        "coordinate_kind": coordinate_kind,
        "frame_center": "topocentric",
        "original_equinox": "J2000",
        "original_reference_frame": "astrometric",
        "original_reduction": "none",
        "receptor_type": "ccd",
        "epoch_tdb": epoch,
        "first_value": 2.0,
        "second_value": -0.3,
        "scan_angle": np.nan,
    }


def _access(
    residuals,
    source_set_id="nm0003",
    reference="Veiga C.H. (1996)\n   Journal",
    coordinate_kind="ra_dec",
    observation_type="absolute",
):
    """One set whose residuals are the given (N, 2) array in radians."""
    residuals = np.asarray(residuals, dtype=float)
    epochs = [float(i) for i in range(len(residuals))]

    link_ends = {
        links.transmitter: links.body_origin_link_end_id("Triton"),
        links.receiver: links.body_reference_point_link_end_id("Earth", "673"),
    }
    single_set = obs.create_single_observation_set(
        settings.model_settings.ObservableType.angular_position_type,
        link_ends,
        [np.array([[0.5], [0.25]])] * len(epochs),
        epochs,
        links.LinkEndType.receiver,
    )
    single_set.set_residuals(residuals.ravel())
    single_set.set_tabulated_weights(np.ones(2 * len(epochs)))

    frame = build_frame(
        [
            _record(epoch, source_set_id, reference, coordinate_kind, observation_type)
            for epoch in epochs
        ]
    )
    frame[OBSERVATION_SET_INDEX_COLUMN] = [0.0] * len(epochs)
    return ObservationAccess.build(obs.ObservationCollection([single_set]), frame)


class TestComponentLabels:
    def test_absolute_ra_dec_is_a_position(self):
        """An absolute RA/Dec observation is a position, not an offset."""
        assert component_labels("ra_dec", "absolute") == (r"$\alpha$", r"$\delta$")

    def test_relative_ra_dec_is_an_offset(self):
        assert component_labels("ra_dec", "relative") == (r"$\Delta\alpha$", r"$\Delta\delta$")

    def test_cartesian_keeps_the_delta_either_way(self):
        """A tangent-plane X/Y offset is already a difference."""
        assert component_labels("cartesian_xy", "absolute") == (r"$\Delta x$", r"$\Delta y$")
        assert component_labels("cartesian_xy", "relative") == (r"$\Delta x$", r"$\Delta y$")

    def test_unknown_falls_back(self):
        assert component_labels("something_else") == ("component 1", "component 2")


class TestPrefitResidualSummaryTable:
    def test_one_row_per_source_plus_total(self):
        sources = {
            "a": _access([[1e-6, 2e-6], [3e-6, 4e-6]]),
            "b": _access([[5e-6, 6e-6]], source_set_id="nm0004"),
        }
        frame = PrefitResidualSummaryTable(sources)._build()
        assert len(frame) == 3
        assert frame["source"].iloc[-1] == "Total"

    def test_counts(self):
        sources = {"a": _access([[1e-6, 2e-6], [3e-6, 4e-6], [5e-6, 6e-6]])}
        frame = PrefitResidualSummaryTable(sources)._build()
        assert frame["n_first"].iloc[0] == 3
        assert frame["n_second"].iloc[0] == 3

    def test_rms_in_arcsec(self):
        # A constant residual of 1e-6 rad has RMS 1e-6 rad = 0.2063 arcsec.
        sources = {"a": _access([[1e-6, 2e-6], [1e-6, 2e-6]])}
        frame = PrefitResidualSummaryTable(sources)._build()
        assert frame["rms_first"].iloc[0] == pytest.approx(1e-6 * ARCSEC, rel=1e-9)
        assert frame["rms_second"].iloc[0] == pytest.approx(2e-6 * ARCSEC, rel=1e-9)

    def test_rms_is_root_mean_square_not_std(self):
        """A non-zero mean must raise the RMS, which is what the table reports."""
        sources = {"a": _access([[1e-6, 0.0], [3e-6, 0.0]])}
        frame = PrefitResidualSummaryTable(sources)._build()
        # sqrt((1 + 9) / 2) = sqrt(5) e-6, not the std of 1.41e-6.
        assert frame["rms_first"].iloc[0] == pytest.approx(np.sqrt(5.0) * 1e-6 * ARCSEC)

    def test_mas_unit(self):
        sources = {"a": _access([[1e-6, 0.0]])}
        frame = PrefitResidualSummaryTable(sources, to_unit="mas")._build()
        assert frame["rms_first"].iloc[0] == pytest.approx(1e-6 * ARCSEC * 1000.0)

    def test_source_name_from_reference_first_line(self):
        sources = {"a": _access([[1e-6, 0.0]], reference="Veiga C.H. (1996)\n   Journal")}
        frame = PrefitResidualSummaryTable(sources)._build()
        assert frame["source"].iloc[0] == "Veiga C.H. (1996)"

    def test_source_labels_override(self):
        sources = {"a": _access([[1e-6, 0.0]])}
        frame = PrefitResidualSummaryTable(
            sources, source_labels={"nm0003": "Veiga et al. (1996)"}
        )._build()
        assert frame["source"].iloc[0] == "Veiga et al. (1996)"

    def test_absolute_ra_dec_labelled_as_a_position(self):
        sources = {"a": _access([[1e-6, 0.0]], observation_type="absolute")}
        frame = PrefitResidualSummaryTable(sources)._build()
        assert frame["type_first"].iloc[0] == r"$\alpha$"
        assert frame["type_second"].iloc[0] == r"$\delta$"

    def test_relative_ra_dec_labelled_as_an_offset(self):
        sources = {"a": _access([[1e-6, 0.0]], observation_type="relative")}
        frame = PrefitResidualSummaryTable(sources)._build()
        assert frame["type_first"].iloc[0] == r"$\Delta\alpha$"
        assert frame["type_second"].iloc[0] == r"$\Delta\delta$"

    def test_cartesian_labelled_as_xy(self):
        sources = {
            "a": _access([[1e-6, 0.0]], coordinate_kind="cartesian_xy", observation_type="relative")
        }
        frame = PrefitResidualSummaryTable(sources)._build()
        assert frame["type_first"].iloc[0] == r"$\Delta x$"
        assert frame["type_second"].iloc[0] == r"$\Delta y$"

    def test_mixed_sources_get_their_own_labels(self):
        """One table can hold absolute and relative sources side by side."""
        sources = {
            "abs": _access([[1e-6, 0.0]], source_set_id="nm0007", observation_type="absolute"),
            "rel": _access([[1e-6, 0.0]], source_set_id="nm0003", observation_type="relative"),
        }
        frame = PrefitResidualSummaryTable(sources)._build()
        by_source = frame.set_index("source")["type_first"]
        assert by_source.iloc[0] == r"$\alpha$"
        assert by_source.iloc[1] == r"$\Delta\alpha$"

    def test_component_labels_override(self):
        """A config can force one label pair for every source."""
        sources = {"a": _access([[1e-6, 0.0]])}
        frame = PrefitResidualSummaryTable(
            sources, component_labels=(r"$\Delta\alpha\cos\delta$", r"$\Delta\delta$")
        )._build()
        assert frame["type_first"].iloc[0] == r"$\Delta\alpha\cos\delta$"
        assert frame["type_second"].iloc[0] == r"$\Delta\delta$"

    def test_refuses_a_collection_without_rejection_applied(self):
        """A collection straight from the collection stage has no ``rejected`` flag.

        ``accepted()`` would then return every row, including the outliers the
        fit discarded, and the table would report pre-rejection statistics while
        claiming to describe the fit's input.  That is a silent 4x error on a
        source with a few bad points, so it is refused.
        """
        access = _access([[1e-6, 0.0]])
        access.frame = access.frame.drop(columns=["rejected"])
        table = PrefitResidualSummaryTable({"a": access})
        with pytest.raises(ValueError, match="no 'rejected' column"):
            table._build()

    def test_rejected_rows_are_excluded(self):
        """The RMS must describe the accepted set, not the raw collection."""
        access = _access([[1e-6, 0.0], [1e-6, 0.0], [10e-6, 0.0]])
        # Mark the third row rejected, as the estimation stage's diff would.
        access.frame.loc[access.frame.index[2], "rejected"] = True

        frame = PrefitResidualSummaryTable({"a": access})._build()
        assert frame["n_first"].iloc[0] == 2
        # Without the rejection the RMS would be sqrt((1+1+100)/3) = 5.83e-6.
        assert frame["rms_first"].iloc[0] == pytest.approx(1e-6 * ARCSEC)

    def test_totals_aggregate_every_source(self):
        sources = {
            "a": _access([[1e-6, 0.0], [1e-6, 0.0]]),
            "b": _access([[1e-6, 0.0]], source_set_id="nm0004"),
        }
        frame = PrefitResidualSummaryTable(sources)._build()
        total = frame.iloc[-1]
        assert total["n_first"] == 3
        assert total["rms_first"] == pytest.approx(1e-6 * ARCSEC)

    def test_unknown_unit_raises(self):
        with pytest.raises(ValueError, match="Unknown unit"):
            PrefitResidualSummaryTable({}, to_unit="furlongs")

    def test_empty_source_is_skipped(self):
        sources = {"a": _access([[1e-6, 0.0]]), "b": _access(np.empty((0, 2)))}
        frame = PrefitResidualSummaryTable(sources)._build()
        # Only source 'a' plus the total.
        assert len(frame) == 2
