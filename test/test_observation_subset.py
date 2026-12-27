"""Tests for subsetting an observation collection and its standard frame.

The subset stage exists so the post-fit residual figures read the collection the
fit actually used.  These tests pin the three properties that makes that safe:
the rejected observations are gone, the residuals and weights of the survivors
are untouched, and the frame's ``observation_set_index`` follows the subset's own
set order so the analysis layer joins the two.
"""

from __future__ import annotations

import numpy as np
import pytest
import tudatpy.estimation.observable_models_setup as settings
import tudatpy.estimation.observations as obs
from tudatpy.estimation.observable_models_setup import links

from orbitdet.analysis import ObservationAccess
from orbitdet.observations.subset import subset_observation_collection
from orbitdet.preprocessing.schema import OBSERVATION_SET_INDEX_COLUMN, build_frame


def _record(epoch: float, observatory_code: str = "673", data_source: str = "nsdb") -> dict:
    return {
        "observed_object": "Triton",
        "observatory_code": observatory_code,
        "data_source": data_source,
        "source_set_id": "nm0003",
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


def _set(epochs, reference_point="673", residuals=None, weights=None):
    link_ends = {
        links.transmitter: links.body_origin_link_end_id("Triton"),
        links.receiver: links.body_reference_point_link_end_id("Earth", reference_point),
    }
    single_set = obs.create_single_observation_set(
        settings.model_settings.ObservableType.angular_position_type,
        link_ends,
        [np.array([[0.5], [0.25]])] * len(epochs),
        list(epochs),
        links.LinkEndType.receiver,
    )
    if residuals is not None:
        single_set.set_residuals(np.asarray(residuals, dtype=float).ravel())
    if weights is not None:
        single_set.set_tabulated_weights(np.asarray(weights, dtype=float).ravel())
    return single_set


def _pair(epochs_per_set, residuals_per_set=None, data_sources=None):
    """A collection of one set per entry, with the frame that describes it."""
    sets = []
    records = []
    set_index = []
    for index, epochs in enumerate(epochs_per_set):
        residuals = None if residuals_per_set is None else residuals_per_set[index]
        sets.append(_set(epochs, residuals=residuals))
        source = "nsdb" if data_sources is None else data_sources[index]
        for epoch in epochs:
            records.append(_record(epoch, data_source=source))
            set_index.append(float(index))
    frame = build_frame(records)
    frame[OBSERVATION_SET_INDEX_COLUMN] = set_index
    return obs.ObservationCollection(sets), frame


class TestSubsetObservationCollection:
    def test_keeps_only_the_selected_source(self):
        collection, frame = _pair(
            [[1.0, 2.0], [3.0]],
            data_sources=["nsdb", "voyager"],
        )

        subset, subset_frame = subset_observation_collection(
            collection, frame, "data_source == 'nsdb'"
        )

        assert len(subset.get_single_observation_sets()) == 1
        assert len(subset_frame) == 2
        assert set(subset_frame["data_source"]) == {"nsdb"}

    def test_remaps_the_set_index_onto_the_subset_order(self):
        """The frame must name the subset's sets, not the original collection's."""
        collection, frame = _pair(
            [[1.0], [2.0], [3.0]],
            data_sources=["voyager", "nsdb", "gaia_archive"],
        )

        subset, subset_frame = subset_observation_collection(
            collection, frame, "data_source == 'gaia_archive'"
        )

        assert len(subset.get_single_observation_sets()) == 1
        assert subset_frame[OBSERVATION_SET_INDEX_COLUMN].tolist() == [0.0]
        # The join must resolve every row: no warning, no null residual.
        access = ObservationAccess.build(subset, subset_frame)
        assert not access.frame["residual_first_rad"].isna().any()

    def test_preserves_residuals_and_weights_of_a_fully_selected_set(self):
        residuals = np.array([[1e-6, -2e-6], [3e-6, -4e-6]])
        weights = np.array([[4.0, 9.0], [16.0, 25.0]])
        collection, frame = _pair([[1.0, 2.0]], residuals_per_set=[residuals])
        collection.get_single_observation_sets()[0].set_tabulated_weights(weights.ravel())

        subset, _ = subset_observation_collection(collection, frame, "data_source == 'nsdb'")

        single_set = subset.get_single_observation_sets()[0]
        np.testing.assert_allclose(np.asarray(single_set.residuals), residuals)
        np.testing.assert_allclose(np.asarray(single_set.weights_vector), weights.ravel())

    def test_drops_the_observations_the_collection_no_longer_holds(self):
        """A post-rejection collection holds fewer epochs than its frame describes."""
        collection, frame = _pair([[1.0, 2.0, 3.0]])
        filtered = obs.ObservationCollection([_set([1.0, 3.0])])

        subset, subset_frame = subset_observation_collection(filtered, frame)

        assert len(subset.get_single_observation_sets()[0].observation_times) == 2
        assert subset_frame["epoch_tdb"].tolist() == [1.0, 3.0]

    def test_partly_selected_set_is_rebuilt_from_the_selected_epochs(self):
        residuals = np.array([[1e-6, 0.0], [2e-6, 0.0], [3e-6, 0.0]])
        collection, frame = _pair([[1.0, 2.0, 3.0]], residuals_per_set=[residuals])
        frame.loc[frame["epoch_tdb"] == 2.0, "observatory_code"] = "689"

        subset, subset_frame = subset_observation_collection(
            collection, frame, "observatory_code == '673'"
        )

        single_set = subset.get_single_observation_sets()[0]
        assert [float(t) for t in single_set.observation_times] == [1.0, 3.0]
        np.testing.assert_allclose(np.asarray(single_set.residuals), residuals[[0, 2]])
        assert subset_frame["epoch_tdb"].tolist() == [1.0, 3.0]

    def test_no_selection_keeps_every_row_the_collection_holds(self):
        collection, frame = _pair([[1.0, 2.0], [3.0]])

        subset, subset_frame = subset_observation_collection(collection, frame)

        assert len(subset.get_single_observation_sets()) == 2
        assert len(subset_frame) == 3

    def test_empty_selection_raises(self):
        collection, frame = _pair([[1.0, 2.0]])

        with pytest.raises(ValueError, match="matches no observation"):
            subset_observation_collection(collection, frame, "data_source == 'gaia_archive'")

    def test_frame_without_a_set_index_raises(self):
        collection, frame = _pair([[1.0, 2.0]])

        without_index = frame.drop(columns=[OBSERVATION_SET_INDEX_COLUMN])

        with pytest.raises(ValueError, match=OBSERVATION_SET_INDEX_COLUMN):
            subset_observation_collection(collection, without_index)

    def test_subset_frame_is_a_copy(self):
        """The caller's frame must not be mutated by the remap."""
        collection, frame = _pair([[1.0], [2.0]], data_sources=["nsdb", "voyager"])
        original = frame[OBSERVATION_SET_INDEX_COLUMN].tolist()

        subset_observation_collection(collection, frame, "data_source == 'voyager'")

        assert frame[OBSERVATION_SET_INDEX_COLUMN].tolist() == original
