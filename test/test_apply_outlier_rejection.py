"""Tests for the ``apply_outlier_rejection`` pipeline stage.

The stage exists so the outlier-rejection report no longer needs an estimation
run: it applies the configured strategies directly to a collection that already
carries its pre-fit residuals.  These tests pin the two properties that make that
substitution safe - the report has the shape the consumers read, and the
strategies are applied without a system of bodies.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import tudatpy.estimation.observable_models_setup as settings
import tudatpy.estimation.observations as obs
from omegaconf import OmegaConf
from tudatpy.estimation.observable_models_setup import links

from orbitdet.preprocessing.schema import OBSERVATION_SET_INDEX_COLUMN, build_frame

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "apply_outlier_rejection.py"

ARCSEC = np.rad2deg(1.0) * 3600.0


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("apply_outlier_rejection", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def _record(epoch: float, observatory_code: str = "673") -> dict:
    return {
        "observed_object": "Triton",
        "observatory_code": observatory_code,
        "data_source": "nsdb",
        "source_set_id": "nm0003",
        "reference": "Veiga C.H. (1996)",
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


def _collection(residuals_arcsec, observatory_code: str = "673"):
    """One set whose residuals are the given ``(N, 2)`` array in arcseconds."""
    residuals = np.asarray(residuals_arcsec, dtype=float) / ARCSEC
    epochs = [float(i) for i in range(len(residuals))]

    link_ends = {
        links.transmitter: links.body_origin_link_end_id("Triton"),
        links.receiver: links.body_reference_point_link_end_id("Earth", observatory_code),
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

    frame = build_frame([_record(epoch, observatory_code) for epoch in epochs])
    frame[OBSERVATION_SET_INDEX_COLUMN] = [0.0] * len(epochs)
    return obs.ObservationCollection([single_set]), frame


def _config(threshold_arcsec: float = 1.5, enabled: bool = True):
    return OmegaConf.create(
        {
            "enabled": enabled,
            "strategies": [
                {"type": "residual_threshold", "threshold_arcsec": threshold_arcsec},
            ],
        }
    )


class TestApplyRejection:
    def test_rejects_the_rows_beyond_the_threshold(self, module):
        collection, frame = _collection([[0.1, 0.1], [5.0, 0.1], [0.1, 0.1]])

        filtered, metadata = module.apply_rejection(collection, frame, _config(1.5))

        assert metadata["n_total_observations"] == 3
        assert metadata["n_accepted"] == 2
        assert metadata["n_rejected"] == 1
        assert len(filtered.get_single_observation_sets()[0].observation_times) == 2

    def test_report_carries_the_per_set_breakdown(self, module):
        collection, frame = _collection([[0.1, 0.1], [5.0, 0.1]])

        _, metadata = module.apply_rejection(collection, frame, _config(1.5))

        assert metadata["n_sets"] == 1
        entry = metadata["per_set"][0]
        assert entry["set_id"] == "nm0003_673"
        assert entry["n_total"] == 2
        assert entry["n_accepted"] == 1
        assert entry["n_rejected"] == 1
        assert entry["strategies"][0]["strategy"] == "residual_threshold"
        assert entry["strategies"][0]["threshold_arcsec"] == pytest.approx(1.5)

    def test_needs_no_system_of_bodies(self, module):
        """The strategies read stored residuals only, so ``bodies=None`` works."""
        collection, frame = _collection([[0.1, 0.1], [5.0, 0.1]])

        filtered, metadata = module.apply_rejection(collection, frame, _config(1.5))

        assert metadata["n_rejected"] == 1
        assert filtered is not collection

    def test_disabled_returns_the_collection_unchanged(self, module):
        collection, frame = _collection([[0.1, 0.1], [5.0, 0.1]])

        filtered, metadata = module.apply_rejection(collection, frame, _config(enabled=False))

        assert filtered is collection
        assert metadata["n_rejected"] == 0
        assert metadata["n_accepted"] == metadata["n_total_observations"] == 2

    def test_disabled_report_keeps_the_engine_shape(self, module):
        """A consumer reads the report whether or not rejection ran."""
        collection, frame = _collection([[0.1, 0.1], [5.0, 0.1]])

        _, metadata = module.apply_rejection(collection, frame, _config(enabled=False))

        assert set(metadata) == {
            "n_sets",
            "n_total_observations",
            "n_accepted",
            "n_rejected",
            "per_set",
        }
        assert metadata["per_set"][0]["set_id"] == "nm0003_673"
        assert metadata["per_set"][0]["strategies"] == []


class TestMaxAbsResidual:
    def test_reports_the_largest_component(self, module):
        collection, _ = _collection([[0.1, -2.0], [0.5, 0.25]])

        assert module._max_abs_residual(collection) == pytest.approx(2.0 / ARCSEC)

    def test_zero_when_every_residual_is_zero(self, module):
        """The collection stage's output has no residuals; the stage warns on it."""
        collection, _ = _collection([[0.0, 0.0], [0.0, 0.0]])

        assert module._max_abs_residual(collection) == 0.0
