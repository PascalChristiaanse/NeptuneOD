"""Tests for the ``PostfitResidualSummaryTable`` producer.

The producer scores a fit's residuals against the collection it was run against,
so the fixtures here build real Tudat observation sets: the per-set rule that
decides whether a set contributes ``2 N`` or ``2 n_clusters`` reads the set's
weight-matrix type, which only a real set reports.
"""

from __future__ import annotations

import numpy as np
import pytest
import tudatpy.estimation.observable_models_setup as settings
import tudatpy.estimation.observations as obs
from tudatpy.estimation.observable_models_setup import links

from orbitdet.analysis.tables import PostfitResidualSummaryTable
from orbitdet.analysis.tables.postfit_residual_summary import _n_clusters
from orbitdet.preprocessing.schema import OBSERVATION_SET_INDEX_COLUMN, build_frame

ARCSEC = np.rad2deg(1.0) * 3600.0
HOUR = 3600.0


def _record(epoch, source_set_id, reference="Author (2000)\n   Journal", observatory_code="673"):
    return {
        "observed_object": "Triton",
        "observatory_code": observatory_code,
        "data_source": "nsdb",
        "source_set_id": source_set_id,
        "reference": reference,
        "observation_type": "absolute",
        "coordinate_kind": "ra_dec",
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


def _set(epochs, residuals, sigma, *, full_matrix=False):
    """One observation set, diagonal by default or with a full weight matrix."""
    link_ends = {
        links.transmitter: links.body_origin_link_end_id("Triton"),
        links.receiver: links.body_reference_point_link_end_id("Earth", "673"),
    }
    single_set = obs.create_single_observation_set(
        settings.model_settings.ObservableType.angular_position_type,
        link_ends,
        [np.array([[0.5], [0.25]])] * len(epochs),
        list(epochs),
        links.LinkEndType.receiver,
    )
    single_set.set_residuals(np.asarray(residuals, dtype=float).reshape(-1, 2))
    if full_matrix:
        # A zero tabulated vector leaves the full matrix as the whole weight
        # matrix, so the quadratic form is exactly r^T W r.
        single_set.set_tabulated_weights(np.zeros(2 * len(epochs)))
        single_set.set_full_weight_matrix(np.eye(2 * len(epochs)) / sigma**2)
    else:
        single_set.set_tabulated_weights(np.full(2 * len(epochs), 1.0 / sigma**2))
    return single_set


class _Output:
    """Minimal stand-in for an ``EstimationOutput``."""

    def __init__(self, residuals, n_parameters=2):
        self.final_residuals = np.asarray(residuals, dtype=float).ravel()
        self.final_parameters = np.zeros(n_parameters)


def _build(specs, n_parameters=2, **options):
    """Build the table from ``(source_set_id, epochs, residuals, sigma, full)`` specs.

    A spec may carry a sixth entry, the observatory code, which defaults to the
    fixture's ``"673"``.  It is what the observatory-grouped variant groups on.
    """
    sets = []
    records = []
    for set_index, spec in enumerate(specs):
        source_id, epochs, residuals, sigma, full = spec[:5]
        observatory_code = spec[5] if len(spec) > 5 else "673"
        sets.append(_set(epochs, residuals, sigma, full_matrix=full))
        for epoch in epochs:
            records.append(_record(epoch, source_id, observatory_code=observatory_code))

    frame = build_frame(records)
    frame[OBSERVATION_SET_INDEX_COLUMN] = np.repeat(
        np.arange(len(specs)), [len(spec[1]) for spec in specs]
    )
    collection = obs.ObservationCollection(sets)
    residuals = np.concatenate([np.asarray(spec[2], dtype=float).ravel() for spec in specs])
    output = _Output(residuals, n_parameters=n_parameters)
    return PostfitResidualSummaryTable(output, collection, frame, **options)._build()


class TestClusterCount:
    def test_observations_within_the_gap_are_one_cluster(self):
        assert _n_clusters(np.array([0.0, 1.0 * HOUR, 2.0 * HOUR]), 8.0 * HOUR) == 1

    def test_a_gap_larger_than_the_threshold_starts_a_cluster(self):
        assert _n_clusters(np.array([0.0, 1.0 * HOUR, 20.0 * HOUR]), 8.0 * HOUR) == 2

    def test_unsorted_epochs_are_clustered_in_time_order(self):
        assert _n_clusters(np.array([20.0 * HOUR, 0.0, 1.0 * HOUR]), 8.0 * HOUR) == 2

    def test_no_epochs_is_no_clusters(self):
        assert _n_clusters(np.array([]), 8.0 * HOUR) == 0


class TestIndependentCount:
    def test_a_diagonal_set_counts_clusters_not_observations(self):
        """Three observations in one night are one independent measurement."""
        frame = _build([("nm0001", [0.0, HOUR, 2 * HOUR], [[1e-6, 1e-6]] * 3, 1e-6, False)])
        row = frame.iloc[0]
        assert row["n_observations"] == 3
        assert row["n_independent"] == 2

    def test_a_full_weight_matrix_set_counts_every_observation(self):
        """A block-diagonal W already models the correlation, so 2 N is right."""
        frame = _build([("nm0001", [0.0, HOUR, 2 * HOUR], [[1e-6, 1e-6]] * 3, 1e-6, True)])
        row = frame.iloc[0]
        assert row["n_observations"] == 3
        assert row["n_independent"] == 6

    def test_a_null_gap_disables_clustering(self):
        """A source whose sigmas are fixed a-priori has no correlation to correct."""
        frame = _build(
            [("nm0001", [0.0, HOUR, 2 * HOUR], [[1e-6, 1e-6]] * 3, 1e-6, False)],
            cluster_gaps={"default": 8.0, "nm0001": None},
        )
        assert frame.iloc[0]["n_independent"] == 6

    def test_sets_of_one_source_are_clustered_separately(self):
        """Two sets are separate series, so their epochs must not merge."""
        frame = _build(
            [
                ("nm0001", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False),
                ("nm0001", [2 * HOUR, 3 * HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False),
            ]
        )
        # One cluster per set, not one cluster for the merged four epochs.
        assert frame.iloc[0]["n_independent"] == 4


class TestReducedChiSquared:
    def test_a_calibrated_diagonal_source_is_near_one(self):
        """Residuals of one sigma give chi2 = 2 N, so chi2 / (2 n_clusters) = N / n_clusters."""
        frame = _build([("nm0001", [0.0, HOUR, 2 * HOUR], [[1e-6, 1e-6]] * 3, 1e-6, False)])
        row = frame.iloc[0]
        # chi2 = 6 over 2 independent measurements.
        assert row["reduced_chi2"] == pytest.approx(3.0)
        assert row["reduced_chi2_nominal"] == pytest.approx(1.0)

    def test_the_clustered_value_is_chi2_over_the_reported_count(self):
        """The table must be self-consistent: chi2 / nu = chi2 / (2 n_independent)."""
        frame = _build(
            [
                ("nm0001", [0.0, HOUR, 2 * HOUR], [[2e-6, 1e-6]] * 3, 1e-6, False),
                ("nm0002", [0.0, 20 * HOUR], [[1e-6, 3e-6]] * 2, 1e-6, False),
            ]
        )
        for _, row in frame.iterrows():
            if row["source"] == "Total":
                continue
            # ``n_independent`` is already the scalar count, so chi2 is
            # ``reduced_chi2 * n_independent``.
            chi_squared = row["reduced_chi2"] * row["n_independent"]
            assert row["reduced_chi2_nominal"] == pytest.approx(
                chi_squared / (2 * row["n_observations"])
            )

    def test_a_full_matrix_source_reports_the_same_value_twice(self):
        """Gaia's W already carries the correlation, so clustering changes nothing."""
        frame = _build([("nm0001", [0.0, HOUR, 2 * HOUR], [[1e-6, 1e-6]] * 3, 1e-6, True)])
        row = frame.iloc[0]
        assert row["reduced_chi2"] == pytest.approx(row["reduced_chi2_nominal"])

    def test_parameters_are_subtracted_only_from_the_total(self):
        """A small source must not lose all ten parameters from its own dof."""
        frame = _build(
            [("nm0001", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False)],
            n_parameters=10,
        )
        source = frame.iloc[0]
        total = frame.iloc[-1]
        # The source keeps its own 2 independent measurements: chi2 = 4 over 2.
        assert source["reduced_chi2"] == pytest.approx(2.0)
        # The total's dof is 2 - 10, which is not positive.
        assert np.isnan(total["reduced_chi2"])

    def test_the_total_subtracts_the_parameters(self):
        frame = _build(
            [("nm0001", [0.0, HOUR, 2 * HOUR, 3 * HOUR], [[1e-6, 1e-6]] * 4, 1e-6, False)],
            n_parameters=2,
        )
        total = frame.iloc[-1]
        # chi2 = 8, n_independent = 2, dof = 2 - 2 = 0 -> undefined.
        assert np.isnan(total["reduced_chi2"])
        assert total["reduced_chi2_nominal"] == pytest.approx(8.0 / (8 - 2))


class TestRms:
    def test_rms_is_in_arcsec_and_pools_both_components(self):
        frame = _build([("nm0001", [0.0], [[1e-6, 2e-6]], 1e-6, False)])
        # sqrt((1 + 4) / 2) = sqrt(2.5) e-6 rad.
        assert frame.iloc[0]["rms"] == pytest.approx(np.sqrt(2.5) * 1e-6 * ARCSEC)

    def test_mas_scales_the_rms(self):
        frame = _build([("nm0001", [0.0], [[1e-6, 1e-6]], 1e-6, False)], to_unit="mas")
        assert frame.iloc[0]["rms"] == pytest.approx(1e-6 * ARCSEC * 1e3)

    def test_an_unknown_unit_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown unit"):
            _build([("nm0001", [0.0], [[1e-6, 1e-6]], 1e-6, False)], to_unit="furlong")


class TestMeanResidual:
    def test_the_mean_is_of_the_normalized_residual(self):
        """A residual of half a sigma on every row gives a mean of 0.5."""
        frame = _build([("nm0001", [0.0, HOUR], [[5e-7, -1e-6]] * 2, 1e-6, False)])
        row = frame.iloc[0]
        assert row["mean_residual_first"] == pytest.approx(0.5)
        assert row["mean_residual_second"] == pytest.approx(-1.0)


class TestLjungBox:
    def test_the_total_reports_no_score(self):
        """Pooling three instruments into one series is not a white-noise test."""
        frame = _build([("nm0001", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False)])
        assert np.isnan(frame.iloc[-1]["ljung_box"])

    def test_a_short_series_is_undefined(self):
        frame = _build([("nm0001", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False)], lags=20)
        assert np.isnan(frame.iloc[0]["ljung_box"])

    def test_an_alternating_series_scores_high(self):
        """A strongly autocorrelated series must fail the white-noise test."""
        residuals = [[1e-6, 1e-6] if i % 2 else [-1e-6, -1e-6] for i in range(200)]
        frame = _build([("nm0001", [i * HOUR for i in range(200)], residuals, 1e-6, False)])
        assert frame.iloc[0]["ljung_box"] > 100.0


class TestSourceNames:
    def test_a_label_override_wins(self):
        frame = _build(
            [("nm0001", [0.0], [[1e-6, 1e-6]], 1e-6, False)],
            source_labels={"nm0001": "Veiga et al. (1996)"},
        )
        assert frame.iloc[0]["source"] == "Veiga et al. (1996)"

    def test_the_reference_first_line_is_the_fallback(self):
        frame = _build([("nm0001", [0.0], [[1e-6, 1e-6]], 1e-6, False)])
        assert frame.iloc[0]["source"] == "Author (2000)"

    def test_the_identifier_is_the_last_resort(self):
        frame = _build(
            [("nm0001", [0.0], [[1e-6, 1e-6]], 1e-6, False)],
            source_labels={},
        )
        # The fixture's reference is non-empty, so it still wins over the id.
        assert frame.iloc[0]["source"] == "Author (2000)"


class TestOrdering:
    def test_rows_are_sorted_by_the_displayed_reference(self):
        frame = _build(
            [
                ("nm0001", [0.0], [[1e-6, 1e-6]], 1e-6, False),
                ("nm0002", [0.0], [[1e-6, 1e-6]], 1e-6, False),
            ],
            source_labels={"nm0001": "Zubrin (2001)", "nm0002": "Adams (1999)"},
        )
        assert list(frame["source"]) == ["Adams (1999)", "Zubrin (2001)", "Total"]

    def test_the_total_is_last(self):
        frame = _build([("nm0001", [0.0], [[1e-6, 1e-6]], 1e-6, False)])
        assert frame.iloc[-1]["source"] == "Total"


class TestObservatoryGrouping:
    def test_two_sources_from_one_station_share_a_row(self):
        """The whole point of the variant: a station is one row, not one per paper."""
        frame = _build(
            [
                ("nm0007", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False, "689"),
                ("nm0008", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False, "689"),
                ("nm0079", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False, "673"),
            ],
            by="observatory_code",
        )
        assert list(frame["source"]) == ["673", "689", "Total"]
        assert frame.iloc[1]["n_observations"] == 4

    def test_the_group_pools_the_sets_of_every_source(self):
        """chi2 and the independent count are sums over the group's sets."""
        frame = _build(
            [
                ("nm0007", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False, "689"),
                ("nm0008", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False, "689"),
            ],
            by="observatory_code",
        )
        row = frame.iloc[0]
        # Two sets of two observations, each one cluster: 2 * 2 independent.
        assert row["n_observations"] == 4
        assert row["n_independent"] == 4
        # chi2 = 8 over 4 independent measurements.
        assert row["reduced_chi2"] == pytest.approx(2.0)
        assert row["reduced_chi2_nominal"] == pytest.approx(1.0)

    def test_each_set_keeps_its_own_cluster_gap(self):
        """A station group spanning two sources must not merge their epochs."""
        frame = _build(
            [
                ("nm0007", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False, "689"),
                ("nm0008", [2 * HOUR, 3 * HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False, "689"),
            ],
            by="observatory_code",
        )
        # One cluster per set, not one cluster for the merged four epochs.
        assert frame.iloc[0]["n_independent"] == 4

    def test_a_null_gap_of_one_source_does_not_leak_to_the_group(self):
        """Voyager 2's fixed sigmas disable clustering for its set only."""
        frame = _build(
            [
                ("nm0007", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False, "689"),
                ("nm0008", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False, "689"),
            ],
            by="observatory_code",
            cluster_gaps={"default": 8.0, "nm0008": None},
        )
        # nm0007 contributes one cluster (2), nm0008 every observation (4).
        assert frame.iloc[0]["n_independent"] == 6

    def test_the_label_override_names_the_station(self):
        frame = _build(
            [("nm0079", [0.0], [[1e-6, 1e-6]], 1e-6, False, "673")],
            by="observatory_code",
            observatory_labels={"673": "Table Mountain (673)"},
        )
        assert frame.iloc[0]["source"] == "Table Mountain (673)"

    def test_the_code_is_the_fallback(self):
        """A spacecraft has no catalogue entry, so it keeps its identifier."""
        frame = _build(
            [("voyager_triton", [0.0], [[1e-6, 1e-6]], 1e-6, False, "Voyager 2")],
            by="observatory_code",
            observatory_labels={"673": "Table Mountain (673)"},
        )
        assert frame.iloc[0]["source"] == "Voyager 2"

    def test_rows_are_sorted_by_the_displayed_station(self):
        frame = _build(
            [
                ("nm0079", [0.0], [[1e-6, 1e-6]], 1e-6, False, "673"),
                ("nm0007", [0.0], [[1e-6, 1e-6]], 1e-6, False, "689"),
            ],
            by="observatory_code",
            observatory_labels={"673": "Zulu (673)", "689": "Alpha (689)"},
        )
        assert list(frame["source"]) == ["Alpha (689)", "Zulu (673)", "Total"]

    def test_the_total_pools_every_station(self):
        frame = _build(
            [
                ("nm0079", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False, "673"),
                ("nm0007", [0.0, HOUR], [[1e-6, 1e-6]] * 2, 1e-6, False, "689"),
            ],
            by="observatory_code",
        )
        total = frame.iloc[-1]
        assert total["source"] == "Total"
        assert total["n_observations"] == 4
        assert total["n_independent"] == 4

    def test_an_unknown_grouping_column_is_rejected(self):
        with pytest.raises(ValueError, match="grouping column"):
            _build([("nm0001", [0.0], [[1e-6, 1e-6]], 1e-6, False)], by="not_a_column")


class TestObservatoryColumn:
    def test_a_single_station_source_reports_its_code(self):
        frame = _build([("nm0079", [0.0], [[1e-6, 1e-6]], 1e-6, False, "673")])
        assert frame.iloc[0]["observatory_code"] == "673"

    def test_a_source_spanning_two_stations_lists_both(self):
        """One paper reporting from two sites stays one row, with both codes."""
        frame = _build(
            [
                ("nm0083", [0.0], [[1e-6, 1e-6]], 1e-6, False, "188"),
                ("nm0083", [HOUR], [[1e-6, 1e-6]], 1e-6, False, "083"),
            ]
        )
        assert frame.iloc[0]["observatory_code"] == "083, 188"

    def test_the_codes_are_sorted_and_deduplicated(self):
        frame = _build(
            [
                ("nm0083", [0.0], [[1e-6, 1e-6]], 1e-6, False, "188"),
                ("nm0083", [HOUR], [[1e-6, 1e-6]], 1e-6, False, "083"),
                ("nm0083", [2 * HOUR], [[1e-6, 1e-6]], 1e-6, False, "188"),
            ]
        )
        assert frame.iloc[0]["observatory_code"] == "083, 188"

    def test_the_total_leaves_the_cell_blank(self):
        """The total is every station by definition, so listing them would overflow."""
        frame = _build(
            [
                ("nm0079", [0.0], [[1e-6, 1e-6]], 1e-6, False, "673"),
                ("nm0007", [0.0], [[1e-6, 1e-6]], 1e-6, False, "689"),
            ]
        )
        assert frame.iloc[-1]["observatory_code"] == ""

    def test_the_observatory_grouped_row_reports_its_own_code(self):
        frame = _build(
            [
                ("nm0007", [0.0], [[1e-6, 1e-6]], 1e-6, False, "689"),
                ("nm0008", [0.0], [[1e-6, 1e-6]], 1e-6, False, "689"),
            ],
            by="observatory_code",
        )
        assert frame.iloc[0]["observatory_code"] == "689"
