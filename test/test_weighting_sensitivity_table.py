"""Tests for the ``WeightingSensitivityTable`` producer."""

from __future__ import annotations

import numpy as np
import pytest
import tudatpy.estimation.observable_models_setup as settings
import tudatpy.estimation.observations as obs
from tudatpy.estimation.observable_models_setup import links

from orbitdet.analysis.statistics import ljung_box
from orbitdet.analysis.tables import WeightingSensitivityTable
from orbitdet.preprocessing.schema import OBSERVATION_SET_INDEX_COLUMN, build_frame


def _record(epoch, source_set_id="nm0001"):
    return {
        "observed_object": "Triton",
        "observatory_code": "673",
        "data_source": "nsdb",
        "source_set_id": source_set_id,
        "reference": "ref",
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


def _set(epochs, residuals, sigma):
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
    single_set.set_tabulated_weights(np.full(2 * len(epochs), 1.0 / sigma**2))
    return single_set


def _collection(epochs, residuals, sigma):
    frame = build_frame([_record(epoch) for epoch in epochs])
    frame[OBSERVATION_SET_INDEX_COLUMN] = np.zeros(len(epochs))
    return obs.ObservationCollection([_set(epochs, residuals, sigma)]), frame


class _Output:
    """Minimal stand-in for an ``EstimationOutput``."""

    def __init__(self, residuals, n_parameters=2):
        self.final_residuals = np.asarray(residuals, dtype=float).ravel()
        self.final_parameters = np.zeros(n_parameters)


class TestLjungBox:
    def test_white_series_has_small_q(self):
        rng = np.random.default_rng(0)
        q, p = ljung_box(rng.normal(size=2000), lags=20)
        assert q < 60.0
        assert p > 0.01

    def test_autocorrelated_series_has_large_q(self):
        rng = np.random.default_rng(0)
        noise = rng.normal(size=2000)
        # A random walk is strongly autocorrelated.
        q, p = ljung_box(np.cumsum(noise), lags=20)
        assert q > 1000.0
        assert p < 1e-6

    def test_short_series_is_nan(self):
        q, p = ljung_box(np.arange(5.0), lags=20)
        assert np.isnan(q) and np.isnan(p)

    def test_constant_series_is_nan(self):
        q, p = ljung_box(np.ones(100), lags=20)
        assert np.isnan(q) and np.isnan(p)


class TestWeightingSensitivityTable:
    def test_metrics_from_applied_weights(self):
        """A residual of exactly one sigma gives chi2 = 2N and rms = sigma."""
        sigma = np.deg2rad(1.0 / 3600.0)
        epochs = np.arange(100, dtype=float)
        residuals = np.full((100, 2), sigma)
        collection, frame = _collection(epochs, residuals, sigma)
        output = _Output(residuals)

        table = WeightingSensitivityTable({"id": output}, {"id": collection}, frame)
        result = table._build()

        assert len(result) == 1
        row = result.iloc[0]
        assert row["n_observations"] == 100
        assert row["chi2"] == pytest.approx(200.0)
        # dof = 2N - p = 200 - 2.
        assert row["reduced_chi2"] == pytest.approx(200.0 / 198.0)
        # The RMS is reported in arcseconds.
        assert row["rms"] == pytest.approx(1.0)
        assert row["mean_residual_first"] == pytest.approx(1.0)
        assert row["mean_residual_second"] == pytest.approx(1.0)

    def test_select_scopes_the_rows(self):
        sigma = np.deg2rad(1.0 / 3600.0)
        epochs = np.arange(10, dtype=float)
        residuals = np.full((10, 2), sigma)
        collection, frame = _collection(epochs, residuals, sigma)
        output = _Output(residuals)

        table = WeightingSensitivityTable(
            {"id": output}, {"id": collection}, frame, select="epoch_tdb < 4"
        )
        row = table._build().iloc[0]
        assert row["n_observations"] == 4

    def test_labels_rename_the_rows(self):
        sigma = np.deg2rad(1.0 / 3600.0)
        epochs = np.arange(10, dtype=float)
        residuals = np.full((10, 2), sigma)
        collection, frame = _collection(epochs, residuals, sigma)
        output = _Output(residuals)

        table = WeightingSensitivityTable(
            {"id": output}, {"id": collection}, frame, labels={"id": "Per file"}
        )
        assert table._build().iloc[0]["strategy"] == "Per file"

    def test_row_order_follows_the_mapping(self):
        sigma = np.deg2rad(1.0 / 3600.0)
        epochs = np.arange(10, dtype=float)
        residuals = np.full((10, 2), sigma)
        collection, frame = _collection(epochs, residuals, sigma)
        output = _Output(residuals)

        table = WeightingSensitivityTable(
            {"b": output, "a": output},
            {"b": collection, "a": collection},
            frame,
        )
        assert table._build()["strategy"].tolist() == ["b", "a"]
