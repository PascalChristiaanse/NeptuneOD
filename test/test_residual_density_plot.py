"""Tests for the ``ResidualDensity`` joint plot (access + standard frame)."""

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
from orbitdet.visualization import ResidualDensity  # noqa: E402

ARCSEC = np.rad2deg(1.0) * 3600.0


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


def _access(n=40):
    """Two observatories with enough points for a 2-D density estimate."""
    rng = np.random.default_rng(0)
    epochs_a = [float(i) for i in range(n)]
    epochs_b = [float(n + i) for i in range(n)]
    res_a = rng.normal(0.0, 1e-6, (n, 2))
    res_b = rng.normal(3e-6, 2e-6, (n, 2))
    set_a = _set(epochs_a, res_a, "673")
    set_b = _set(epochs_b, res_b, "689")
    frame = build_frame(
        [_record(e, station="673") for e in epochs_a]
        + [_record(e, station="689") for e in epochs_b]
    )
    frame[OBSERVATION_SET_INDEX_COLUMN] = [0.0] * n + [1.0] * n
    return ObservationAccess.build(obs.ObservationCollection([set_a, set_b]), frame)


def _cfg(**density_cfg):
    return OmegaConf.create(density_cfg)


class TestResidualDensity:
    def test_joint_axes_carry_contours(self):
        access = _access()
        plot = ResidualDensity(_cfg(), access)
        fig, ax = plot._make_figure()
        # One filled contour set per cluster.
        assert len(ax.collections) == 2
        plt.close(fig)

    def test_marginal_histograms_present(self):
        access = _access()
        plot = ResidualDensity(_cfg(), access)
        fig, ax = plot._make_figure()
        # Joint axes plus the two marginal axes.
        assert len(fig.axes) == 3
        marginal_x, marginal_y = fig.axes[1], fig.axes[2]
        assert len(marginal_x.patches) > 0
        assert len(marginal_y.patches) > 0
        plt.close(fig)

    def test_marginals_share_the_joint_limits(self):
        access = _access()
        plot = ResidualDensity(_cfg(), access)
        fig, ax = plot._make_figure()
        marginal_x, marginal_y = fig.axes[1], fig.axes[2]
        assert marginal_x.get_xlim() == pytest.approx(ax.get_xlim())
        assert marginal_y.get_ylim() == pytest.approx(ax.get_ylim())
        plt.close(fig)

    def test_groups_by_observatory_default(self):
        access = _access()
        plot = ResidualDensity(_cfg(), access)
        fig, ax = plot._make_figure()
        # The legend is figure-level, below the joint axes.
        assert len(fig.legends) == 1
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        # An observatory cluster is labelled "Name (code)" from the MPC catalogue.
        assert any("(673)" in label for label in labels)
        assert any("(689)" in label for label in labels)
        plt.close(fig)

    def test_group_by_argument_overrides_default(self):
        access = _access()
        plot = ResidualDensity(_cfg(group_by="source_set_id"), access)
        fig, ax = plot._make_figure()
        # Both sets share source_set_id "nm0001" -> a single contour set.
        assert len(ax.collections) == 1
        plt.close(fig)

    def test_mas_unit(self):
        access = _access()
        plot = ResidualDensity(_cfg(axes={"unit": "mas"}), access)
        fig, ax = plot._make_figure()
        # 1e-6 rad in mas = 1e-6 * ARCSEC * 1000; the joint axes must span it.
        assert ax.get_xlim()[1] > 1e-6 * ARCSEC * 1000.0
        plt.close(fig)

    def test_rejected_rows_excluded_by_default(self):
        access = _access()
        access.frame.loc[access.frame.index[0], "rejected"] = True
        plot = ResidualDensity(_cfg(), access)
        fig, ax = plot._make_figure()
        # The rejected row is gone, so the 673 cluster has n - 1 points.
        assert len(ax.collections) == 2
        plt.close(fig)

    def test_unknown_grouping_column_raises(self):
        access = _access()
        plot = ResidualDensity(_cfg(group_by="not_a_column"), access)
        with pytest.raises(ValueError, match="not in the standard frame"):
            plot._make_figure()

    def test_single_point_cluster_is_skipped(self):
        """A lone observation has no shape to contour, so it is dropped."""
        access = _access()
        # Keep one 689 row and reject the rest of that cluster.
        rejected = access.frame.index[access.frame["observatory_code"] == "689"][1:]
        access.frame.loc[rejected, "rejected"] = True
        plot = ResidualDensity(_cfg(), access)
        fig, ax = plot._make_figure()
        assert len(ax.collections) == 1
        plt.close(fig)

    def test_legend_fits_the_page_width(self):
        """Long observatory names must not push the legend off the canvas.

        ``legend.ncols`` is an upper bound; the plotter reduces the column count
        until the measured legend fits, so a full-page figure with many named
        stations still gets a readable legend.
        """
        access = _access()
        plot = ResidualDensity(_cfg(legend={"ncols": 3}), access)
        fig, ax = plot._make_figure()
        fig.canvas.draw()
        legend = fig.legends[0]
        assert legend.get_window_extent().width <= fig.bbox.width
        plt.close(fig)

    def test_builds_under_journal_style(self):
        """The journal style enables constrained layout globally.

        ``JointGrid`` lays itself out with ``tight_layout``, which would warn and
        fight that engine, so the plotter disables it for its own figure only.
        """
        from orbitdet.visualization.style import apply_style

        saved = dict(matplotlib.rcParams)
        try:
            apply_style("A&A")
            access = _access()
            plot = ResidualDensity(_cfg(), access)
            fig, ax = plot._make_figure()
            assert len(fig.axes) == 3
            plt.close(fig)
        finally:
            matplotlib.rcParams.update(saved)
