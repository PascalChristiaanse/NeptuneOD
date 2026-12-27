"""Tests for the refactored ``Residuals`` plot (access + clustering)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import tudatpy.estimation.observable_models_setup as settings  # noqa: E402
import tudatpy.estimation.observations as obs  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from tudatpy.estimation.observable_models_setup import links  # noqa: E402

from orbitdet.analysis import ObservationAccess  # noqa: E402
from orbitdet.preprocessing.schema import OBSERVATION_SET_INDEX_COLUMN, build_frame  # noqa: E402
from orbitdet.visualization import Residuals  # noqa: E402
from orbitdet.visualization.residual_base import (  # noqa: E402
    _epoch_markers,
    _legend_text,
    _observatory_label,
)


def _record(station: str, epoch: float) -> dict:
    return {
        "observed_object": "Triton",
        "observatory_code": station,
        "data_source": "nsdb",
        "source_set_id": f"src_{station}",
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
    }


def _set(epochs, residuals, weights, reference_point):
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
    single_set.set_residuals(np.asarray(residuals, dtype=float).ravel())
    single_set.set_tabulated_weights(np.asarray(weights, dtype=float).ravel())
    return single_set


def _access():
    """Two sets at different observatories, so clustering has something to split."""
    set_a = _set(
        [1.0, 2.0],
        np.array([[1e-6, -2e-6], [3e-6, -4e-6]]),
        np.ones((2, 2)),
        reference_point="673",
    )
    set_b = _set([3.0], np.array([[5e-6, 6e-6]]), np.ones((1, 2)), reference_point="689")
    frame = build_frame([_record("673", 1.0), _record("673", 2.0), _record("689", 3.0)])
    frame[OBSERVATION_SET_INDEX_COLUMN] = [0.0, 0.0, 1.0]
    collection = obs.ObservationCollection([set_a, set_b])
    return ObservationAccess.build(collection, frame)


def _cfg(**residuals_cfg):
    return OmegaConf.create(residuals_cfg)


class TestResidualsGrouping:
    def test_default_groups_by_observatory(self):
        plot = Residuals(_cfg(), _access())
        fig, axs = plot._make_figure()
        # Two observatories -> two scatter series on each axis.
        assert len(axs[0].collections) == 2
        assert len(axs[1].collections) == 2
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert any("673" in label for label in labels)
        assert any("689" in label for label in labels)
        plt.close(fig)

    def test_panels_side_by_side_share_y_axis(self):
        plot = Residuals(_cfg(), _access())
        fig, axs = plot._make_figure()
        assert len(axs) == 2
        # Side by side: same vertical extent, different horizontal extent.
        left, right = axs[0].get_position(), axs[1].get_position()
        assert left.y0 == pytest.approx(right.y0)
        assert left.y1 == pytest.approx(right.y1)
        assert left.x1 < right.x0
        # One shared y axis, two independent x axes.
        assert axs[0].get_shared_y_axes().joined(axs[0], axs[1])
        assert not axs[0].get_shared_x_axes().joined(axs[0], axs[1])
        plt.close(fig)

    def test_single_figure_legend(self):
        plot = Residuals(_cfg(), _access())
        fig, axs = plot._make_figure()
        assert len(fig.legends) == 1
        assert axs[0].get_legend() is None
        assert axs[1].get_legend() is None
        plt.close(fig)

    def test_legend_names_observatory(self):
        """An ``observatory_code`` cluster is labelled ``Name (code)``."""
        plot = Residuals(_cfg(), _access())
        fig, axs = plot._make_figure()
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert any("Table Mountain Observatory, Wrightwood (673)" in label for label in labels)
        plt.close(fig)

    def test_legend_has_no_rms(self):
        """The legend names the series only; the RMS is not part of the label."""
        plot = Residuals(_cfg(), _access())
        fig, axs = plot._make_figure()
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert labels
        assert not any("RMS" in label for label in labels)
        plt.close(fig)

    def test_group_by_set_id(self):
        plot = Residuals(_cfg(group_by="set_id"), _access())
        fig, axs = plot._make_figure()
        assert len(axs[0].collections) == 2
        plt.close(fig)

    def test_group_by_source_set_id(self):
        plot = Residuals(_cfg(group_by="source_set_id"), _access())
        fig, axs = plot._make_figure()
        assert len(axs[0].collections) == 2
        plt.close(fig)

    def test_group_by_single_value_is_one_series(self):
        plot = Residuals(_cfg(group_by="coordinate_kind"), _access())
        fig, axs = plot._make_figure()
        assert len(axs[0].collections) == 1
        plt.close(fig)

    def test_config_group_by_used(self):
        plot = Residuals(_cfg(group_by="source_set_id"), _access())
        fig, axs = plot._make_figure()
        assert len(axs[0].collections) == 2
        plt.close(fig)

    def test_unknown_group_by_raises(self):
        plot = Residuals(_cfg(group_by="not_a_column"), _access())
        with pytest.raises(ValueError, match="not_a_column"):
            plot._make_figure()

    def test_points_are_in_arcsec_by_default(self):
        plot = Residuals(_cfg(), _access())
        fig, axs = plot._make_figure()
        offsets = axs[0].collections[0].get_offsets()
        # First residual 1e-6 rad -> ~0.206 arcsec.
        assert offsets[0, 1] == pytest.approx(np.rad2deg(1e-6) * 3600.0, rel=1e-3)
        plt.close(fig)

    def test_mas_unit(self):
        plot = Residuals(_cfg(axes={"unit": "mas"}), _access())
        fig, axs = plot._make_figure()
        offsets = axs[0].collections[0].get_offsets()
        assert offsets[0, 1] == pytest.approx(np.rad2deg(1e-6) * 3600.0 * 1e3, rel=1e-3)
        plt.close(fig)

    def test_rejected_rows_excluded_by_default(self):
        access = _access()
        # Mark the 689 row rejected and refresh the frame.
        access.frame.loc[access.frame["set_id"] == "689", "rejected"] = True
        plot = Residuals(_cfg(), access)
        fig, axs = plot._make_figure()
        assert len(axs[0].collections) == 1  # only 673 remains
        plt.close(fig)

    def test_include_rejected(self):
        access = _access()
        access.frame.loc[access.frame["set_id"] == "689", "rejected"] = True
        plot = Residuals(_cfg(include_rejected=True), access)
        fig, axs = plot._make_figure()
        assert len(axs[0].collections) == 2
        plt.close(fig)

    def test_plot_outliers_false_drops_rejected_rows(self):
        """A figure that must not show the discarded rows says so once."""
        access = _access()
        access.frame.loc[access.frame["set_id"] == "689", "rejected"] = True
        plot = Residuals(_cfg(include_rejected=True, plot_outliers=False), access)
        fig, axs = plot._make_figure()
        assert len(axs[0].collections) == 1
        plt.close(fig)

    def test_plot_outliers_defaults_to_true(self):
        """Without the key, ``include_rejected`` alone decides."""
        access = _access()
        access.frame.loc[access.frame["set_id"] == "689", "rejected"] = True
        plot = Residuals(_cfg(include_rejected=True), access)
        assert plot.plot_outliers is True
        plt.close("all")

    def test_legend_honours_ncols(self):
        """``legend.ncols`` must reach the figure legend."""
        plot = Residuals(_cfg(legend={"ncols": 1}), _access())
        fig, axs = plot._make_figure()
        assert fig.legends[0]._ncols == 1
        plt.close(fig)

    def test_legend_fits_the_figure_width(self):
        """A wide legend is narrowed until it fits the page.

        Observatory names are long, so the configured column count can produce a
        legend wider than the figure.  The column count is an upper bound and is
        reduced until the measured legend fits.
        """
        plot = Residuals(_cfg(legend={"ncols": 6}), _access())
        fig, ax = plt.subplots(figsize=(4.0, 3.0), layout="constrained")
        for index in range(9):
            ax.scatter([index], [index], label=f"Observatory With A Long Name ({index:03d})")
        plot._figure_legend(fig, ax)
        fig.canvas.draw()
        assert fig.legends[0]._ncols < 6
        assert fig.legends[0].get_window_extent().width <= fig.bbox.width
        plt.close(fig)


class TestEpochMarkers:
    """Vertical event lines, e.g. Voyager 2's Triton encounter."""

    def test_no_markers_by_default(self):
        assert _epoch_markers(_cfg()) == []

    def test_single_mapping_is_accepted(self):
        """A one-marker figure need not write a list."""
        markers = _epoch_markers(_cfg(epoch_markers={"epoch": "1989-08-25T09:10:56"}))
        assert len(markers) == 1
        assert markers[0]["epoch"] == pd.Timestamp("1989-08-25T09:10:56")

    def test_defaults_are_filled_in(self):
        markers = _epoch_markers(_cfg(epoch_markers=[{"epoch": "1989-08-25T09:10:56"}]))
        assert markers[0]["color"] == "red"
        assert markers[0]["linestyle"] == "--"
        assert markers[0]["linewidth"] == pytest.approx(1.5)
        assert markers[0]["label"] is None

    def test_entry_without_epoch_is_skipped(self):
        markers = _epoch_markers(_cfg(epoch_markers=[{"label": "no epoch"}]))
        assert markers == []

    def test_line_is_drawn_on_both_panels(self):
        """The panels share an x axis, so a line on one alone would mislead."""
        plot = Residuals(
            _cfg(epoch_markers=[{"epoch": "1989-08-25T09:10:56", "label": "Encounter"}]),
            _access(),
        )
        fig, axs = plot._make_figure()
        for ax in axs:
            vertical = [line for line in ax.lines if line.get_xdata()[0] == line.get_xdata()[1]]
            assert len(vertical) == 1
            # matplotlib keeps the Timestamp and converts it at draw time.
            assert pd.Timestamp(vertical[0].get_xdata()[0]) == pd.Timestamp("1989-08-25T09:10:56")
        plt.close(fig)

    def test_labelled_marker_enters_the_legend(self):
        plot = Residuals(
            _cfg(epoch_markers=[{"epoch": "1989-08-25T09:10:56", "label": "Encounter"}]),
            _access(),
        )
        fig, axs = plot._make_figure()
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert "Encounter" in labels
        # The series labels survive alongside the marker.
        assert any("Table Mountain" in label for label in labels)
        plt.close(fig)

    def test_unlabelled_marker_stays_out_of_the_legend(self):
        plot = Residuals(_cfg(epoch_markers=[{"epoch": "1989-08-25T09:10:56"}]), _access())
        fig, axs = plot._make_figure()
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert not any("Encounter" in label for label in labels)
        plt.close(fig)

    def test_marker_does_not_add_a_second_legend(self):
        plot = Residuals(
            _cfg(epoch_markers=[{"epoch": "1989-08-25T09:10:56", "label": "Encounter"}]),
            _access(),
        )
        fig, axs = plot._make_figure()
        assert len(fig.legends) == 1
        plt.close(fig)


class TestObservatoryLabel:
    def test_known_code_is_named(self):
        assert _observatory_label("673") == "Table Mountain Observatory, Wrightwood (673)"

    def test_code_is_zero_padded(self):
        assert _observatory_label(83) == "Holosiivskyi district-Kyiv (083)"

    def test_unknown_code_is_returned_unchanged(self):
        # Spacecraft carry a body name rather than an MPC code.
        assert _observatory_label("Gaia") == "Gaia"

    def test_missing_catalogue_entry_is_returned_unchanged(self):
        assert _observatory_label("ZZZ") == "ZZZ"


class TestGroupLabels:
    """A figure grouped by an identifier column names its series from the config."""

    def test_legend_uses_the_configured_name(self):
        plot = Residuals(
            _cfg(group_by="source_set_id", group_labels={"src_673": "Walker & Harrington (1988)"}),
            _access(),
        )
        fig, axs = plot._make_figure()
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert "Walker & Harrington (1988)" in labels
        # The identifier itself is replaced, not shown beside the name.
        assert not any("src_673" in label for label in labels)
        plt.close(fig)

    def test_unmapped_value_falls_back_to_the_identifier(self):
        """A partial mapping is allowed: the other series keeps its own value."""
        plot = Residuals(
            _cfg(group_by="source_set_id", group_labels={"src_673": "Walker & Harrington (1988)"}),
            _access(),
        )
        fig, axs = plot._make_figure()
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert "src_689" in labels
        plt.close(fig)

    def test_observatory_grouping_is_unaffected(self):
        """The mapping only overrides the values it names."""
        plot = Residuals(_cfg(group_labels={"src_673": "Walker & Harrington (1988)"}), _access())
        fig, axs = plot._make_figure()
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert any("Table Mountain Observatory, Wrightwood (673)" in label for label in labels)
        plt.close(fig)

    def test_latex_escapes_are_undone_for_the_legend(self):
        """The shared mapping is written for the tables, which emit it verbatim."""
        plot = Residuals(
            _cfg(
                group_by="source_set_id", group_labels={"src_673": r"Walker \& Harrington (1988)"}
            ),
            _access(),
        )
        fig, axs = plot._make_figure()
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert "Walker & Harrington (1988)" in labels
        plt.close(fig)

    def test_multi_column_grouping_names_each_value(self):
        plot = Residuals(
            _cfg(
                group_by=["source_set_id", "observatory_code"],
                group_labels={"src_673": "Walker & Harrington (1988)"},
            ),
            _access(),
        )
        fig, axs = plot._make_figure()
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert any("Walker & Harrington (1988)" in label for label in labels)
        plt.close(fig)


class TestLegendText:
    def test_latex_escapes_are_undone(self):
        assert _legend_text(r"Walker \& Harrington (1988)") == "Walker & Harrington (1988)"

    def test_plain_text_passes_through(self):
        assert _legend_text("Walker & Harrington (1988)") == "Walker & Harrington (1988)"

    def test_mathtext_is_left_alone(self):
        assert _legend_text("$\\alpha_0$") == "$\\alpha_0$"


class TestSelect:
    """``select`` scopes the plotted rows, which is how one station is isolated."""

    def test_select_keeps_one_station(self):
        plot = Residuals(_cfg(select="observatory_code == '673'"), _access())
        fig, axs = plot._make_figure()
        # One station -> one series per panel, whatever the grouping column is.
        assert len(axs[0].collections) == 1
        assert len(axs[1].collections) == 1
        plt.close(fig)

    def test_select_is_applied_before_grouping(self):
        """The slice decides which series exist, so grouping sees only its rows."""
        plot = Residuals(
            _cfg(
                group_by="source_set_id",
                select="observatory_code == '673'",
                group_labels={"src_673": "Walker & Harrington (1988)"},
            ),
            _access(),
        )
        fig, axs = plot._make_figure()
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert labels == ["Walker & Harrington (1988)"]
        plt.close(fig)

    def test_select_matching_nothing_draws_no_series(self):
        """A station with no rows is an empty figure, not an error."""
        plot = Residuals(_cfg(select="observatory_code == 'ZZZ'"), _access())
        fig, axs = plot._make_figure()
        assert len(axs[0].collections) == 0
        assert len(axs[1].collections) == 0
        plt.close(fig)

    def test_no_select_keeps_every_row(self):
        plot = Residuals(_cfg(), _access())
        fig, axs = plot._make_figure()
        assert len(axs[0].collections) == 2
        plt.close(fig)


def _two_channel_access():
    """Two sources at two stations, so both channels have something to split.

    ``src_673`` published from 673 only and ``src_shared`` from both stations,
    so one source spans stations and one station published several sources -
    which is the case the two-channel encoding exists for.
    """
    set_a = _set(
        [1.0, 2.0],
        np.array([[1e-6, -2e-6], [3e-6, -4e-6]]),
        np.ones((2, 2)),
        reference_point="673",
    )
    set_b = _set([3.0], np.array([[5e-6, 6e-6]]), np.ones((1, 2)), reference_point="673")
    set_c = _set([4.0], np.array([[7e-6, 8e-6]]), np.ones((1, 2)), reference_point="689")
    records = [
        _record("673", 1.0),
        _record("673", 2.0),
        _record("673", 3.0),
        _record("689", 4.0),
    ]
    records[2]["source_set_id"] = "src_shared"
    records[3]["source_set_id"] = "src_shared"
    frame = build_frame(records)
    frame[OBSERVATION_SET_INDEX_COLUMN] = [0.0, 0.0, 1.0, 2.0]
    collection = obs.ObservationCollection([set_a, set_b, set_c])
    return ObservationAccess.build(collection, frame)


class TestTwoChannelEncoding:
    """Colour for one column, marker shape for another."""

    def test_marker_by_splits_the_series_by_both_columns(self):
        plot = Residuals(
            _cfg(group_by="source_set_id", marker_by="observatory_code"),
            _two_channel_access(),
        )
        fig, axs = plot._make_figure()
        # src_673@673, src_shared@689, src_shared@689 (two sets) -> three series.
        assert len(axs[0].collections) == 3
        plt.close(fig)

    def test_series_sharing_a_source_share_a_colour(self):
        plot = Residuals(
            _cfg(group_by="source_set_id", marker_by="observatory_code"),
            _two_channel_access(),
        )
        fig, axs = plot._make_figure()
        colors = [tuple(collection.get_facecolor()[0]) for collection in axs[0].collections]
        # Sorted: src_673@673, src_shared@673, src_shared@689.
        assert colors[1] == colors[2]
        assert colors[0] != colors[1]
        plt.close(fig)

    def test_series_sharing_a_station_share_a_marker(self):
        plot = Residuals(
            _cfg(group_by="source_set_id", marker_by="observatory_code"),
            _two_channel_access(),
        )
        fig, axs = plot._make_figure()
        markers = [collection.get_paths()[0].vertices.shape for collection in axs[0].collections]
        # Sorted: src_673@673, src_shared@673, src_shared@689.
        assert markers[0] == markers[1]
        assert markers[1] != markers[2]
        plt.close(fig)

    def test_one_legend_per_channel(self):
        plot = Residuals(
            _cfg(
                group_by="source_set_id",
                marker_by="observatory_code",
                legend={"titles": {"group_by": "Source", "marker_by": "Observatory"}},
            ),
            _two_channel_access(),
        )
        fig, axs = plot._make_figure()
        assert len(fig.legends) == 2
        titles = [legend.get_title().get_text() for legend in fig.legends]
        assert titles == ["Source", "Observatory"]
        plt.close(fig)

    def test_colour_legend_names_each_source_once(self):
        plot = Residuals(
            _cfg(group_by="source_set_id", marker_by="observatory_code"),
            _two_channel_access(),
        )
        fig, axs = plot._make_figure()
        labels = [text.get_text() for text in fig.legends[0].get_texts()]
        assert labels == ["src_673", "src_shared"]
        plt.close(fig)

    def test_marker_legend_names_each_station_once(self):
        plot = Residuals(
            _cfg(group_by="source_set_id", marker_by="observatory_code"),
            _two_channel_access(),
        )
        fig, axs = plot._make_figure()
        labels = [text.get_text() for text in fig.legends[1].get_texts()]
        assert len(labels) == 2
        assert any("673" in label for label in labels)
        assert any("689" in label for label in labels)
        plt.close(fig)

    def test_legends_are_stacked_below_the_axes(self):
        plot = Residuals(
            _cfg(group_by="source_set_id", marker_by="observatory_code"),
            _two_channel_access(),
        )
        fig, axs = plot._make_figure()
        fig.canvas.draw()
        first, second = (legend.get_window_extent() for legend in fig.legends)
        # The first group is drawn lowest, the second above it.
        assert first.y1 <= second.y0
        # Both stay clear of the axes and inside the canvas.
        assert second.y1 <= axs[0].get_window_extent().y0
        assert first.y0 >= 0.0
        plt.close(fig)

    def test_without_marker_by_the_marker_cycles_with_the_series(self):
        """The historical single-channel behaviour is unchanged."""
        plot = Residuals(_cfg(group_by="source_set_id"), _two_channel_access())
        fig, axs = plot._make_figure()
        assert len(fig.legends) == 1
        assert len(axs[0].collections) == 2
        plt.close(fig)

    def test_unknown_marker_by_raises(self):
        plot = Residuals(
            _cfg(group_by="source_set_id", marker_by="not_a_column"),
            _two_channel_access(),
        )
        with pytest.raises(ValueError, match="not_a_column"):
            plot._make_figure()
        plt.close("all")


class TestMarkerAssignment:
    """Markers may repeat, but never within one colour group."""

    def test_markers_are_unique_within_a_colour_group(self):
        plot = Residuals(
            _cfg(group_by="observatory_code", marker_by="source_set_id"),
            _two_channel_access(),
        )
        fig, axs = plot._make_figure()
        frame = plot._frame(unit="arcsec", scan=False, normalized=False)
        by_colour = {}
        for series in plot._series(frame):
            by_colour.setdefault(tuple(series["color"]), []).append(series["marker"])
        for markers in by_colour.values():
            assert len(markers) == len(set(markers))
        plt.close(fig)

    def test_a_marker_value_keeps_one_shape_across_colours(self):
        """A source observed from two stations is one shape in both colours."""
        plot = Residuals(
            _cfg(group_by="observatory_code", marker_by="source_set_id"),
            _two_channel_access(),
        )
        frame = plot._frame(unit="arcsec", scan=False, normalized=False)
        shapes = {}
        for series in plot._series(frame):
            shapes.setdefault(series["marker_label"], set()).add(series["marker"])
        # ``src_shared`` was observed from both stations.
        assert shapes["src_shared"] == {next(iter(shapes["src_shared"]))}
        plt.close("all")

    def test_marker_legend_uses_the_same_shapes_as_the_series(self):
        plot = Residuals(
            _cfg(group_by="observatory_code", marker_by="source_set_id"),
            _two_channel_access(),
        )
        fig, axs = plot._make_figure()
        frame = plot._frame(unit="arcsec", scan=False, normalized=False)
        drawn = {series["marker_label"]: series["marker"] for series in plot._series(frame)}
        legend = {
            text.get_text(): handle.get_marker()
            for handle, text in zip(
                fig.legends[1].legend_handles, fig.legends[1].get_texts(), strict=True
            )
        }
        assert legend == drawn
        plt.close(fig)

    def test_marker_legend_entries_carry_their_station_colour(self):
        """The shape alone repeats, so the entry is drawn in its station's colour."""
        plot = Residuals(
            _cfg(group_by="observatory_code", marker_by="source_set_id"),
            _two_channel_access(),
        )
        fig, axs = plot._make_figure()
        frame = plot._frame(unit="arcsec", scan=False, normalized=False)
        colors_of = {}
        for series in plot._series(frame):
            colors_of.setdefault(series["marker_label"], set()).add(tuple(series["color"]))
        for handle, text in zip(
            fig.legends[1].legend_handles, fig.legends[1].get_texts(), strict=True
        ):
            # A source observed from several stations has several colours; the
            # legend shows the first, so membership is what can be asserted.
            assert tuple(handle.get_color()) in colors_of[text.get_text()]
        plt.close(fig)

    def test_more_values_than_shapes_still_draws_every_series(self):
        """A colour group wider than the marker cycle falls back to cycling."""
        plot = Residuals(
            _cfg(group_by="coordinate_kind", marker_by="source_set_id"),
            _two_channel_access(),
        )
        fig, axs = plot._make_figure()
        frame = plot._frame(unit="arcsec", scan=False, normalized=False)
        assert len(plot._series(frame)) == len(axs[0].collections)
        plt.close(fig)
