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
