"""Tests for the ``OutlierRejectionTable`` producer."""

from __future__ import annotations

import numpy as np
import pytest
import tudatpy.estimation.observable_models_setup as settings
import tudatpy.estimation.observations as obs
from tudatpy.estimation.observable_models_setup import links

from orbitdet.analysis import ObservationAccess
from orbitdet.analysis.tables import OutlierRejectionTable
from orbitdet.preprocessing.schema import OBSERVATION_SET_INDEX_COLUMN, build_frame


def _record(epoch, station="673", source_set_id="nm0001"):
    return {
        "observed_object": "Triton",
        "observatory_code": station,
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


def _set(epochs, reference_point="673"):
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
    single_set.set_residuals(np.zeros(2 * len(epochs)))
    single_set.set_tabulated_weights(np.ones(2 * len(epochs)))
    return single_set


def _pair(kept_per_set, all_per_set, stations=None):
    """Build the (pre-rejection, filtered) access pair.

    ``all_per_set[i]`` are the epochs set ``i`` was built from; ``kept_per_set[i]``
    the ones that survived rejection.
    """
    stations = stations or ["673"] * len(all_per_set)

    records = []
    set_index = []
    for index, epochs in enumerate(all_per_set):
        for epoch in epochs:
            # A distinct source_set_id per set keeps ``set_id`` unique, which is
            # what the default grouping keys on.
            records.append(_record(epoch, station=stations[index], source_set_id=f"nm{index:04d}"))
            set_index.append(float(index))
    frame = build_frame(records)
    frame[OBSERVATION_SET_INDEX_COLUMN] = set_index

    full = ObservationAccess.build(
        obs.ObservationCollection(
            [_set(epochs, station) for epochs, station in zip(all_per_set, stations)]
        ),
        frame,
    )
    filtered = ObservationAccess.build(
        obs.ObservationCollection(
            [_set(epochs, station) for epochs, station in zip(kept_per_set, stations)]
        ),
        frame,
    )
    return full, filtered


class TestOutlierRejectionTable:
    def test_counts_per_set(self):
        full, filtered = _pair(
            kept_per_set=[[1.0, 2.0], [3.0]],
            all_per_set=[[1.0, 2.0, 5.0], [3.0, 4.0]],
        )
        table = OutlierRejectionTable(full, filtered)
        frame = table._build()

        # Two sets plus the totals row.
        assert len(frame) == 3
        assert frame["n_total"].tolist()[:2] == [3, 2]
        assert frame["n_accepted"].tolist()[:2] == [2, 1]
        assert frame["n_rejected"].tolist()[:2] == [1, 1]

    def test_source_column_and_sorting(self):
        """With source labels the rows carry the name and sort by it."""
        full, filtered = _pair(
            kept_per_set=[[1.0], [3.0]],
            all_per_set=[[1.0, 2.0], [3.0, 4.0]],
        )
        labels = {"nm0000": "Zeta et al. (2020)", "nm0001": "Alpha et al. (1990)"}
        frame = OutlierRejectionTable(full, filtered, source_labels=labels)._build()

        assert "source" in frame.columns
        # Sorted by the displayed name, not the set id.
        assert frame["source"].tolist()[:2] == ["Alpha et al. (1990)", "Zeta et al. (2020)"]
        assert frame["source"].iloc[-1] == "Total"

    def test_observatory_code_is_carried(self):
        full, filtered = _pair(
            kept_per_set=[[1.0], [3.0]],
            all_per_set=[[1.0, 2.0], [3.0, 4.0]],
            stations=["673", "874"],
        )
        frame = OutlierRejectionTable(full, filtered, columns=("observatory_code",))._build()
        # The totals row carries an empty string in every non-count column.
        assert set(frame["observatory_code"].iloc[:-1]) == {"673", "874"}

    def test_totals_row(self):
        full, filtered = _pair(
            kept_per_set=[[1.0], [3.0]],
            all_per_set=[[1.0, 2.0], [3.0, 4.0, 5.0]],
        )
        frame = OutlierRejectionTable(full, filtered)._build()

        total = frame.iloc[-1]
        # ``source`` is always derived now, so the totals label goes there.
        assert total["source"] == "Total"
        assert total["n_total"] == 5
        assert total["n_accepted"] == 2
        assert total["n_rejected"] == 3
        assert total["rejected_percent"] == pytest.approx(60.0)

    def test_rejected_percent(self):
        full, filtered = _pair(
            kept_per_set=[[1.0, 2.0, 3.0]],
            all_per_set=[[1.0, 2.0, 3.0, 4.0]],
        )
        frame = OutlierRejectionTable(full, filtered)._build()
        assert frame["rejected_percent"].iloc[0] == pytest.approx(25.0)

    def test_no_rejections_gives_an_empty_table(self):
        """With the default filter, a run that rejected nothing has no rows."""
        full, filtered = _pair(kept_per_set=[[1.0, 2.0]], all_per_set=[[1.0, 2.0]])
        frame = OutlierRejectionTable(full, filtered)._build()
        assert frame.empty

    def test_no_rejections_gives_zero_when_unfiltered(self):
        full, filtered = _pair(kept_per_set=[[1.0, 2.0]], all_per_set=[[1.0, 2.0]])
        frame = OutlierRejectionTable(full, filtered, only_rejected=False)._build()
        assert frame["n_rejected"].iloc[0] == 0
        assert frame["rejected_percent"].iloc[0] == pytest.approx(0.0)

    def test_group_by_observatory(self):
        full, filtered = _pair(
            kept_per_set=[[1.0], [3.0]],
            all_per_set=[[1.0, 2.0], [3.0, 4.0]],
            stations=["673", "689"],
        )
        frame = OutlierRejectionTable(full, filtered, by=("observatory_code",))._build()
        assert frame["observatory_code"].tolist()[:2] == ["673", "689"]
        assert frame["n_rejected"].tolist()[:2] == [1, 1]

    def test_unknown_grouping_column_raises(self):
        full, filtered = _pair(kept_per_set=[[1.0]], all_per_set=[[1.0]])
        table = OutlierRejectionTable(full, filtered, by=("not_a_column",))
        with pytest.raises(ValueError, match="not in the frame"):
            table._build()

    def test_extra_columns_are_carried_through(self):
        full, filtered = _pair(kept_per_set=[[1.0]], all_per_set=[[1.0, 2.0]])
        frame = OutlierRejectionTable(full, filtered, columns=("observatory_code",))._build()
        assert frame["observatory_code"].iloc[0] == "673"

    def test_only_rejected_keeps_the_affected_sets(self):
        full, filtered = _pair(
            kept_per_set=[[1.0, 2.0], [3.0]],
            all_per_set=[[1.0, 2.0, 5.0], [3.0]],
        )
        frame = OutlierRejectionTable(full, filtered)._build()
        # The second set lost nothing, so only the first and the total remain.
        assert len(frame) == 2
        assert frame["n_rejected"].tolist() == [1, 1]

    def test_only_rejected_false_lists_every_set(self):
        full, filtered = _pair(
            kept_per_set=[[1.0, 2.0], [3.0]],
            all_per_set=[[1.0, 2.0, 5.0], [3.0]],
        )
        frame = OutlierRejectionTable(full, filtered, only_rejected=False)._build()
        assert len(frame) == 3
        assert frame["n_rejected"].tolist()[:2] == [1, 0]

    def test_totals_describe_the_rows_shown(self):
        """The totals must not include the sets the filter removed."""
        full, filtered = _pair(
            kept_per_set=[[1.0], [3.0, 4.0]],
            all_per_set=[[1.0, 2.0], [3.0, 4.0]],
        )
        frame = OutlierRejectionTable(full, filtered)._build()
        total = frame.iloc[-1]
        assert total["n_total"] == 2
        assert total["n_rejected"] == 1

    def test_marks_rejection_on_the_pre_rejection_frame(self):
        """The table must not mutate the filtered layer's counts."""
        full, filtered = _pair(kept_per_set=[[1.0]], all_per_set=[[1.0, 2.0]])
        OutlierRejectionTable(full, filtered)._build()
        # The pre-rejection frame now carries the flag the diff derived.
        assert int(full.frame["rejected"].sum()) == 1
