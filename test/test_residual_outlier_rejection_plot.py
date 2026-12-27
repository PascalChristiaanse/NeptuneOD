"""Tests for the ``ResidualOutlierRejection`` plotter."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import tudatpy.estimation.observable_models_setup as settings  # noqa: E402
import tudatpy.estimation.observations as obs  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from tudatpy.estimation.observable_models_setup import links  # noqa: E402

from orbitdet.analysis import ObservationAccess  # noqa: E402
from orbitdet.preprocessing.schema import OBSERVATION_SET_INDEX_COLUMN, build_frame  # noqa: E402
from orbitdet.visualization import ResidualOutlierRejection  # noqa: E402


def _record(epoch, station="673"):
    return {
        "observed_object": "Triton",
        "observatory_code": station,
        "data_source": "nsdb",
        "source_set_id": "nm0001",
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


def _set(epochs, residuals, reference_point):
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
    single_set.set_tabulated_weights(np.ones(2 * len(epochs)))
    return single_set


def _access(rejected_epochs=(), station="673"):
    """One observatory; the given epochs are dropped from its set.

    Dropping an epoch from the set is exactly what the outlier engine does, so
    the access layer marks the corresponding frame row as rejected.  ``station``
    is the observatory code, which is what a scoped threshold's ``select`` query
    matches on.
    """
    all_epochs = [1.0, 2.0, 3.0]
    residuals = np.array([[1e-6, 2e-6], [3e-6, 4e-6], [5e-6, 6e-6]])
    keep = [i for i, epoch in enumerate(all_epochs) if epoch not in rejected_epochs]
    set_a = _set([all_epochs[i] for i in keep], residuals[keep], station)

    frame = build_frame([_record(epoch, station) for epoch in all_epochs])
    frame[OBSERVATION_SET_INDEX_COLUMN] = [0.0, 0.0, 0.0]
    return ObservationAccess.build(obs.ObservationCollection([set_a]), frame)


def _cfg(**cfg):
    return OmegaConf.create(cfg)


class TestResidualOutlierRejection:
    def test_marks_the_rejected_rows(self):
        access = _access(rejected_epochs=(2.0,))
        plot = ResidualOutlierRejection(_cfg(include_rejected=True), access)
        fig, axs = plot._make_figure()
        # One accepted series plus one rejected overlay per panel.
        assert len(axs[0].collections) == 2
        rejected = axs[0].collections[1].get_offsets()
        assert len(rejected) == 1
        plt.close(fig)

    def test_rejected_marker_is_distinct(self):
        access = _access(rejected_epochs=(2.0,))
        plot = ResidualOutlierRejection(_cfg(include_rejected=True), access)
        fig, axs = plot._make_figure()
        # The rejected overlay is the collection carrying the configured marker.
        markers = [collection.get_paths()[0].vertices.shape for collection in axs[0].collections]
        assert len(markers) == 2
        # The rejected overlay is drawn with the "x" marker, which has a
        # different vertex count from the default circle.
        assert markers[0] != markers[1]
        plt.close(fig)

    def test_rejected_drawn_above_accepted(self):
        access = _access(rejected_epochs=(2.0,))
        plot = ResidualOutlierRejection(_cfg(include_rejected=True), access)
        fig, axs = plot._make_figure()
        assert axs[0].collections[1].get_zorder() > axs[0].collections[0].get_zorder()
        plt.close(fig)

    def test_threshold_lines_drawn(self):
        access = _access(rejected_epochs=(2.0,))
        cfg = _cfg(
            include_rejected=True,
            outlier_rejection={
                "strategies": [{"type": "residual_threshold", "threshold_arcsec": 1.5}]
            },
        )
        plot = ResidualOutlierRejection(cfg, access)
        fig, axs = plot._make_figure()
        levels = [line.get_ydata()[0] for line in axs[0].lines]
        assert 1.5 in levels
        assert -1.5 in levels
        plt.close(fig)

    def test_scoped_threshold_drawn_when_the_frame_matches(self):
        """A scoped band is drawn when the plotted rows fall inside its scope."""
        access = _access(rejected_epochs=(2.0,), station="Voyager 2")
        cfg = _cfg(
            include_rejected=True,
            outlier_rejection={
                "strategies": [
                    {
                        "type": "residual_threshold",
                        "threshold_arcsec": 5,
                        "select": "observatory_code == 'Voyager 2'",
                    },
                    {
                        "type": "residual_threshold",
                        "threshold_arcsec": 1.5,
                        "select": "observatory_code != 'Voyager 2'",
                    },
                ]
            },
        )
        plot = ResidualOutlierRejection(cfg, access)
        fig, axs = plot._make_figure()
        levels = {line.get_ydata()[0] for line in axs[0].lines}
        assert {5.0, -5.0} <= levels
        assert not {1.5, -1.5} & levels
        plt.close(fig)

    def test_scoped_threshold_skipped_when_the_frame_is_outside_its_scope(self):
        """A band that scopes out every plotted row is not drawn.

        The Voyager 2 figure shows only Voyager 2, so the 1.5" band that scopes
        the spacecraft out must not appear on it.
        """
        access = _access(rejected_epochs=(2.0,), station="673")
        cfg = _cfg(
            include_rejected=True,
            outlier_rejection={
                "strategies": [
                    {
                        "type": "residual_threshold",
                        "threshold_arcsec": 5,
                        "select": "observatory_code == 'Voyager 2'",
                    },
                    {
                        "type": "residual_threshold",
                        "threshold_arcsec": 1.5,
                        "select": "observatory_code != 'Voyager 2'",
                    },
                ]
            },
        )
        plot = ResidualOutlierRejection(cfg, access)
        fig, axs = plot._make_figure()
        levels = {line.get_ydata()[0] for line in axs[0].lines}
        assert {1.5, -1.5} <= levels
        assert not {5.0, -5.0} & levels
        plt.close(fig)

    def test_non_threshold_strategies_are_ignored(self):
        access = _access(rejected_epochs=(2.0,))
        cfg = _cfg(
            include_rejected=True,
            outlier_rejection={
                "strategies": [
                    {"type": "epoch_filter", "epochs_to_remove": [2.0]},
                ]
            },
        )
        plot = ResidualOutlierRejection(cfg, access)
        fig, axs = plot._make_figure()
        assert len(axs[0].lines) == 0
        plt.close(fig)

    def test_legend_names_the_rejected_count(self):
        access = _access(rejected_epochs=(2.0,))
        plot = ResidualOutlierRejection(_cfg(include_rejected=True), access)
        fig, axs = plot._make_figure()
        labels = [text.get_text() for text in fig.legends[0].get_texts()]
        assert any("Rejected (1)" in label for label in labels)
        plt.close(fig)

    def test_suptitle_reports_the_counts(self):
        access = _access(rejected_epochs=(2.0,))
        cfg = _cfg(
            include_rejected=True,
            titles={"suptitle": "accepted {n_accepted} rejected {n_rejected} of {n_total}"},
        )
        plot = ResidualOutlierRejection(cfg, access)
        fig, axs = plot._make_figure()
        assert fig._suptitle.get_text() == "accepted 2 rejected 1 of 3"
        plt.close(fig)

    def test_missing_rejected_column_raises(self):
        """A frame with no ``rejected`` column cannot separate the two halves."""
        access = _access()
        access.frame = access.frame.drop(columns=["rejected"])
        plot = ResidualOutlierRejection(_cfg(include_rejected=True), access)
        with pytest.raises(ValueError, match="no 'rejected' column"):
            plot._make_figure()

    def test_marker_sizes_come_from_the_config(self):
        access = _access(rejected_epochs=(2.0,))
        cfg = _cfg(
            include_rejected=True,
            styling={"marker_size": 12, "rejected_size": 200},
        )
        plot = ResidualOutlierRejection(cfg, access)
        fig, axs = plot._make_figure()
        sizes = [collection.get_sizes()[0] for collection in axs[0].collections]
        assert 12 in sizes
        assert 200 in sizes
        plt.close(fig)

    def test_legend_marker_size_defaults_to_the_overlay_size(self):
        access = _access(rejected_epochs=(2.0,))
        cfg = _cfg(include_rejected=True, styling={"rejected_size": 100})
        plot = ResidualOutlierRejection(cfg, access)
        fig, axs = plot._make_figure()
        # sqrt(100) = 10 points, the same visual size as the scatter overlay.
        assert fig.legends[0].legend_handles[-1].get_markersize() == pytest.approx(10.0)
        plt.close(fig)

    def test_legend_marker_size_can_be_overridden(self):
        access = _access(rejected_epochs=(2.0,))
        cfg = _cfg(
            include_rejected=True,
            styling={"rejected_size": 100, "legend_marker_size": 4},
        )
        plot = ResidualOutlierRejection(cfg, access)
        fig, axs = plot._make_figure()
        assert fig.legends[0].legend_handles[-1].get_markersize() == pytest.approx(4.0)
        plt.close(fig)

    def test_no_rejections_still_draws(self):
        access = _access()
        plot = ResidualOutlierRejection(_cfg(include_rejected=True), access)
        fig, axs = plot._make_figure()
        # Only the accepted series; no rejected overlay.
        assert len(axs[0].collections) == 1
        plt.close(fig)
