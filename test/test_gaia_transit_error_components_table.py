"""Tests for the ``GaiaTransitErrorComponentsTable`` producer."""

from __future__ import annotations

import numpy as np
import pytest
import tudatpy.estimation.observable_models_setup as settings
import tudatpy.estimation.observations as obs
from tudatpy.estimation.observable_models_setup import links

from orbitdet.analysis import ObservationAccess
from orbitdet.analysis.tables import GaiaTransitErrorComponentsTable
from orbitdet.preprocessing.schema import OBSERVATION_SET_INDEX_COLUMN, build_frame

#: One radian in milliarcseconds, for asserting the reported numbers.
MAS_PER_RAD = np.rad2deg(1.0) * 3600.0 * 1e3


def _record(epoch, scan_angle):
    return {
        "observed_object": "Triton",
        "observatory_code": "Gaia",
        "data_source": "gaia",
        "source_set_id": "gaia_triton",
        "reference": "ref",
        "observation_type": "absolute",
        "coordinate_kind": "ra_dec",
        "frame_center": "barycentric",
        "original_equinox": "J2000",
        "original_reference_frame": "astrometric",
        "original_reduction": "none",
        "receptor_type": "ccd",
        "epoch_tdb": epoch,
        "first_value": 2.0,
        "second_value": -0.3,
        "scan_angle": scan_angle,
    }


def _access(epochs, residuals, scan_angles=None):
    """Build an access layer from per-observation ``(first, second)`` residuals.

    ``scan_angles`` defaults to zero, which puts the second residual component
    along-scan and the first across-scan.
    """
    epochs = list(epochs)
    residuals = np.asarray(residuals, dtype=float)
    scan_angles = [0.0] * len(epochs) if scan_angles is None else list(scan_angles)

    link_ends = {
        links.transmitter: links.body_origin_link_end_id("Triton"),
        links.receiver: links.body_reference_point_link_end_id("Earth", "SSB"),
    }
    single_set = obs.create_single_observation_set(
        settings.model_settings.ObservableType.angular_position_type,
        link_ends,
        [np.array([[0.5], [0.25]])] * len(epochs),
        epochs,
        links.LinkEndType.receiver,
    )
    single_set.set_residuals(residuals.ravel())
    single_set.set_tabulated_weights(np.ones(residuals.size))

    frame = build_frame([_record(epoch, psi) for epoch, psi in zip(epochs, scan_angles)])
    frame[OBSERVATION_SET_INDEX_COLUMN] = np.zeros(len(epochs))
    return ObservationAccess.build(obs.ObservationCollection([single_set]), frame)


class TestGaiaTransitErrorComponentsTable:
    def test_one_row_per_scan_axis(self):
        access = _access([0.0, 1.0], [[1e-6, 2e-6], [3e-6, 4e-6]])
        frame = GaiaTransitErrorComponentsTable(access)._build()

        assert frame["component"].tolist() == ["Along-scan", "Across-scan"]
        assert len(frame) == 2

    def test_counts_observations_and_transits(self):
        # Two transits: [0, 1] and [10000, 10001].
        access = _access(
            [0.0, 1.0, 10000.0, 10001.0],
            [[1e-6, 2e-6], [3e-6, 4e-6], [5e-6, 6e-6], [7e-6, 8e-6]],
        )
        frame = GaiaTransitErrorComponentsTable(access)._build()

        assert frame["n_observations"].tolist() == [4, 4]
        assert frame["n_transits"].tolist() == [2, 2]

    def test_random_is_within_transit_scatter(self):
        """A constant offset per transit is systematic, not random."""
        # Along-scan is the second component.  Each transit sits at a different
        # level but is internally tight, so all the scatter is systematic.
        access = _access(
            [0.0, 1.0, 10000.0, 10001.0],
            [[0.0, 1e-6], [0.0, 1e-6], [0.0, 5e-6], [0.0, 5e-6]],
        )
        frame = GaiaTransitErrorComponentsTable(access)._build()
        along = frame.loc[frame["component"] == "Along-scan"].iloc[0]

        assert along["random"] == pytest.approx(0.0, abs=1e-9)
        # The transit means differ by 4e-6 rad, so the systematic term is not 0.
        assert along["systematic"] > 0.0

    def test_systematic_is_spread_of_transit_means(self):
        # Two transits, each with a single observation: the within-transit
        # scatter is undefined and the systematic term is the spread of the two
        # means.
        access = _access([0.0, 10000.0], [[0.0, 1e-6], [0.0, 3e-6]])
        frame = GaiaTransitErrorComponentsTable(access)._build()
        along = frame.loc[frame["component"] == "Along-scan"].iloc[0]

        # Sample std (ddof=1) of [1e-6, 3e-6] is sqrt(2)*1e-6.
        assert along["systematic"] == pytest.approx(np.sqrt(2.0) * 1e-6 * MAS_PER_RAD, rel=1e-6)

    def test_reports_in_mas_by_default(self):
        access = _access([0.0, 1.0], [[1e-6, 2e-6], [3e-6, 4e-6]])
        frame = GaiaTransitErrorComponentsTable(access)._build()
        # The values are in mas, so they are ~1e3 larger than the radians.
        assert frame["random"].max() > 1.0

    def test_unit_is_configurable(self):
        access = _access([0.0, 1.0], [[1e-6, 2e-6], [3e-6, 4e-6]])
        mas = GaiaTransitErrorComponentsTable(access, to_unit="mas")._build()
        arcsec = GaiaTransitErrorComponentsTable(access, to_unit="arcsec")._build()

        assert mas["random"].iloc[0] == pytest.approx(arcsec["random"].iloc[0] * 1e3, rel=1e-9)

    def test_unknown_unit_raises(self):
        access = _access([0.0], [[1e-6, 2e-6]])
        with pytest.raises(ValueError, match="Unknown unit"):
            GaiaTransitErrorComponentsTable(access, to_unit="furlongs")

    def test_transit_gap_is_configurable(self):
        """A wider gap merges transits that the default splits."""
        access = _access(
            [0.0, 1.0, 10000.0, 10001.0],
            [[1e-6, 2e-6], [3e-6, 4e-6], [5e-6, 6e-6], [7e-6, 8e-6]],
        )
        split = GaiaTransitErrorComponentsTable(access)._build()
        merged = GaiaTransitErrorComponentsTable(access, transit_gap_seconds=1e9)._build()

        assert split["n_transits"].iloc[0] == 2
        assert merged["n_transits"].iloc[0] == 1

    def test_raises_without_scan_angle(self):
        """The decomposition is defined in the scan frame, so it needs one."""
        access = _access([0.0, 1.0], [[1e-6, 2e-6], [3e-6, 4e-6]], scan_angles=[np.nan, np.nan])
        with pytest.raises(ValueError, match="scan angle"):
            GaiaTransitErrorComponentsTable(access)._build()

    def test_rejected_rows_excluded_by_default(self):
        access = _access(
            [0.0, 1.0, 10000.0, 10001.0],
            [[1e-6, 2e-6], [3e-6, 4e-6], [5e-6, 6e-6], [7e-6, 8e-6]],
        )
        access.frame.loc[access.frame.index[-1], "rejected"] = True

        excluded = GaiaTransitErrorComponentsTable(access)._build()
        included = GaiaTransitErrorComponentsTable(access, include_rejected=True)._build()

        assert excluded["n_observations"].iloc[0] == 3
        assert included["n_observations"].iloc[0] == 4

    def test_columns_are_the_documented_set(self):
        access = _access([0.0, 1.0], [[1e-6, 2e-6], [3e-6, 4e-6]])
        frame = GaiaTransitErrorComponentsTable(access)._build()
        assert list(frame.columns) == [
            "component",
            "n_observations",
            "n_transits",
            "random",
            "systematic",
        ]
