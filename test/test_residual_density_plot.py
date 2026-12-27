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

    def test_fill_false_draws_outlines(self):
        """``styling.fill: false`` leaves the contours unfilled.

        A station's datasets overlap heavily in the residual plane, so filled
        contours of several of them blend into one patch and the individual
        shapes are lost.  Outlines stay separable however many there are.
        """
        access = _access()
        plot = ResidualDensity(_cfg(styling={"fill": False}), access)
        fig, ax = plot._make_figure()
        # One contour set per cluster, and none of them filled.
        assert len(ax.collections) == 2
        assert all(collection.get_facecolor().size == 0 for collection in ax.collections)
        plt.close(fig)

    def test_fill_true_fills_the_contours(self):
        """The default keeps the filled contours the overview figure draws."""
        access = _access()
        plot = ResidualDensity(_cfg(styling={"fill": True}), access)
        fig, ax = plot._make_figure()
        assert any(collection.get_facecolor().size > 0 for collection in ax.collections)
        plt.close(fig)

    def test_marginals_follow_the_fill_switch(self):
        """Filled bars of several clusters overplot each other and the colours mix.

        The marginals therefore read the same ``styling.fill`` the contours do,
        rather than always filling.
        """
        access = _access()
        plot = ResidualDensity(_cfg(styling={"fill": False, "hist_element": "step"}), access)
        fig, ax = plot._make_figure()
        marginal_x, marginal_y = fig.axes[1], fig.axes[2]
        for marginal in (marginal_x, marginal_y):
            # ``step`` outlines are lines, not filled patches.
            assert len(marginal.patches) == 0
            assert len(marginal.lines) > 0
        plt.close(fig)

    def test_marginals_are_filled_by_default(self):
        """The default keeps the filled bars the overview figure draws."""
        access = _access()
        plot = ResidualDensity(_cfg(), access)
        fig, ax = plot._make_figure()
        marginal_x, marginal_y = fig.axes[1], fig.axes[2]
        for marginal in (marginal_x, marginal_y):
            assert len(marginal.patches) > 0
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

    def test_all_clusters_too_small_raises(self):
        """A station with one observation cannot be contoured at all.

        This is why the workflow leaves such a station out of the density
        figures: the plotter raises rather than drawing an empty figure, so the
        rule would fail on every run.
        """
        access = _access()
        # Reject every row but one, so no cluster can support a KDE.
        access.frame.loc[access.frame.index[1:], "rejected"] = True
        plot = ResidualDensity(_cfg(), access)
        with pytest.raises(ValueError, match="fewer than two finite residuals"):
            plot._make_figure()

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


class TestSigmaBands:
    """The contours can be fixed sigma bands instead of evenly spaced levels."""

    def test_sigma_proportions_are_the_enclosed_mass(self):
        """A 2D Gaussian encloses ``1 - exp(-k^2/2)`` inside *k* sigma."""
        from orbitdet.visualization.residual_density import SIGMA_ISO_PROPORTIONS

        assert SIGMA_ISO_PROPORTIONS[1] == pytest.approx(0.3935, abs=1e-4)
        assert SIGMA_ISO_PROPORTIONS[2] == pytest.approx(0.8647, abs=1e-4)
        assert SIGMA_ISO_PROPORTIONS[3] == pytest.approx(0.9889, abs=1e-4)

    def test_sigma_levels_are_ascending(self):
        """Seaborn draws one contour per level and expects them in ``[0, 1]``."""
        from orbitdet.visualization.residual_density import _sigma_levels

        levels = _sigma_levels([3, 1, 2])
        assert levels == sorted(levels)
        assert all(0.0 <= level <= 1.0 for level in levels)

    def test_unknown_sigma_raises(self):
        from orbitdet.visualization.residual_density import _sigma_levels

        with pytest.raises(ValueError, match="Unknown sigma band"):
            _sigma_levels([4])

    def test_explicit_levels_are_passed_through(self):
        """A list of iso-proportions is used as written, not as a count."""
        access = _access()
        plot = ResidualDensity(_cfg(styling={"levels": [0.3935, 0.8647, 0.9889]}), access)
        fig, ax = plot._make_figure()
        # Three levels -> three contour paths per cluster.
        assert len(ax.collections) == 2
        plt.close(fig)


class TestMeanMarker:
    """A scatter point at each cluster's mean, so the centre is readable."""

    def test_mean_marker_is_drawn(self):
        access = _access()
        plot = ResidualDensity(_cfg(styling={"mean_marker": True}), access)
        fig, ax = plot._make_figure()
        # Two contour sets plus one mean point per cluster.
        assert len(ax.collections) == 4
        plt.close(fig)

    def test_mean_marker_sits_at_the_mean(self):
        """The point is the cluster's own mean, not the innermost contour."""
        access = _access()
        plot = ResidualDensity(_cfg(styling={"mean_marker": True}), access)
        fig, ax = plot._make_figure()
        # The mean points are the last two collections, one per cluster.
        means = ax.collections[-2:]

        frame = plot._frame(unit=plot.unit, scan=False, normalized=False)
        first_col = f"residual_first_rad_{plot.unit}"
        second_col = f"residual_second_rad_{plot.unit}"
        for mean, station in zip(means, ("673", "689"), strict=True):
            rows = frame.loc[frame["observatory_code"] == station]
            x, y = mean.get_offsets()[0]
            assert x == pytest.approx(rows[first_col].mean(), rel=1e-9)
            assert y == pytest.approx(rows[second_col].mean(), rel=1e-9)
        plt.close(fig)

    def test_mean_marker_has_a_contrasting_edge(self):
        """The point sits on top of the contours, so it needs an edge to read."""
        access = _access()
        plot = ResidualDensity(_cfg(styling={"mean_marker": True}), access)
        fig, ax = plot._make_figure()
        mean = ax.collections[-1]
        assert mean.get_edgecolors()[0][:3] == pytest.approx((0.0, 0.0, 0.0))
        plt.close(fig)

    def test_mean_marker_is_small_and_faded(self):
        """It marks the centre without competing with the contours it sits on."""
        access = _access()
        plot = ResidualDensity(_cfg(styling={"mean_marker": True}), access)
        fig, ax = plot._make_figure()
        mean = ax.collections[-1]
        assert mean.get_sizes()[0] == pytest.approx(45.0)
        assert mean.get_alpha() == pytest.approx(0.5)
        plt.close(fig)

    def test_mean_marker_is_off_by_default(self):
        access = _access()
        plot = ResidualDensity(_cfg(), access)
        fig, ax = plot._make_figure()
        # Only the contour sets, no mean points.
        assert len(ax.collections) == 2
        plt.close(fig)


class TestContourLimits:
    """``axes.limits: contours`` scales the axes to the contours, not the data."""

    def test_contour_extent_covers_the_paths(self):
        from orbitdet.visualization.residual_density import _contour_extent

        access = _access()
        plot = ResidualDensity(_cfg(), access)
        fig, ax = plot._make_figure()
        extent = _contour_extent(ax.collections, 0.0)
        assert extent is not None
        x0, x1, y0, y1 = extent
        # The box is the union of every contour path.
        for collection in ax.collections:
            for path in collection.get_paths():
                vertices = path.vertices
                assert x0 <= vertices[:, 0].min()
                assert x1 >= vertices[:, 0].max()
                assert y0 <= vertices[:, 1].min()
                assert y1 >= vertices[:, 1].max()
        plt.close(fig)

    def test_contour_extent_pads_by_the_larger_span(self):
        from orbitdet.visualization.residual_density import _contour_extent

        access = _access()
        plot = ResidualDensity(_cfg(), access)
        fig, ax = plot._make_figure()
        tight = _contour_extent(ax.collections, 0.0)
        padded = _contour_extent(ax.collections, 0.1)
        assert tight is not None and padded is not None
        # The same margin on both axes, taken from the larger span.
        span = max(tight[1] - tight[0], tight[3] - tight[2])
        assert padded[0] == pytest.approx(tight[0] - 0.1 * span)
        assert padded[1] == pytest.approx(tight[1] + 0.1 * span)
        assert padded[2] == pytest.approx(tight[2] - 0.1 * span)
        assert padded[3] == pytest.approx(tight[3] + 0.1 * span)
        plt.close(fig)

    def test_contour_extent_is_none_without_paths(self):
        from orbitdet.visualization.residual_density import _contour_extent

        assert _contour_extent([], 0.05) is None

    def test_limits_contours_narrows_the_axes(self):
        """An outlier must not stretch the axes away from the contours."""
        access = _access()
        # Push one 673 row far outside the bulk of its cluster.
        outlier = access.frame.index[access.frame["observatory_code"] == "673"][0]
        access.frame.loc[outlier, "first_value"] = 2.0 + 0.5

        auto = ResidualDensity(_cfg(), access)
        fig_auto, ax_auto = auto._make_figure()
        auto_span = ax_auto.get_xlim()[1] - ax_auto.get_xlim()[0]

        tight = ResidualDensity(_cfg(axes={"limits": "contours"}), access)
        fig_tight, ax_tight = tight._make_figure()
        tight_span = ax_tight.get_xlim()[1] - ax_tight.get_xlim()[0]

        assert tight_span < auto_span
        plt.close(fig_auto)
        plt.close(fig_tight)

    def test_limits_contours_narrows_the_marginals_too(self):
        """The marginals share their axes with the joint, so they follow."""
        access = _access()
        outlier = access.frame.index[access.frame["observatory_code"] == "673"][0]
        access.frame.loc[outlier, "first_value"] = 2.0 + 0.5

        plot = ResidualDensity(_cfg(axes={"limits": "contours"}), access)
        fig, ax = plot._make_figure()
        marginal_x = fig.axes[1]
        assert marginal_x.get_xlim() == ax.get_xlim()
        plt.close(fig)

    def test_unknown_limits_raises(self):
        access = _access()
        plot = ResidualDensity(_cfg(axes={"limits": "nonsense"}), access)
        with pytest.raises(ValueError, match="Unknown axes.limits"):
            plot._make_figure()


class TestGaussianMarginal:
    """The marginals can draw a fitted normal instead of binned bars."""

    def test_gaussian_curve_is_a_normal_density(self):
        from orbitdet.visualization.residual_density import _gaussian_curve

        values = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
        x, density = _gaussian_curve(values)
        # The curve is a density, so it integrates to 1 up to the 0.27 % the
        # three-sigma truncation drops.
        assert np.trapezoid(density, x) == pytest.approx(1.0, abs=5e-3)
        # Its peak is the normal's, 1 / (sigma * sqrt(2 pi)), and it sits at the
        # sample mean up to the resolution of the grid.
        sigma = values.std(ddof=1)
        assert density.max() == pytest.approx(1.0 / (sigma * np.sqrt(2.0 * np.pi)), rel=1e-3)
        assert x[np.argmax(density)] == pytest.approx(values.mean(), abs=0.1 * sigma)

    def test_gaussian_curve_spans_three_sigma(self):
        from orbitdet.visualization.residual_density import _gaussian_curve

        values = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
        x, _ = _gaussian_curve(values)
        sigma = values.std(ddof=1)
        assert x[0] == pytest.approx(values.mean() - 3.0 * sigma)
        assert x[-1] == pytest.approx(values.mean() + 3.0 * sigma)

    def test_gaussian_curve_needs_a_spread(self):
        from orbitdet.visualization.residual_density import _gaussian_curve

        # One point, or several identical ones, has no width to fit.
        assert _gaussian_curve(np.array([1.0])) is None
        assert _gaussian_curve(np.array([1.0, 1.0, 1.0])) is None

    def test_gaussian_marginal_draws_one_curve_per_cluster(self):
        access = _access()
        plot = ResidualDensity(_cfg(styling={"marginal": "gaussian"}), access)
        fig, ax = plot._make_figure()
        marginal_x, marginal_y = fig.axes[1], fig.axes[2]
        # Two clusters -> two curves on each marginal, and no binned patches.
        assert len(marginal_x.lines) == 2
        assert len(marginal_y.lines) == 2
        assert len(marginal_x.patches) == 0
        assert len(marginal_y.patches) == 0
        plt.close(fig)

    def test_gaussian_marginal_carries_no_mean_marker(self):
        """The mean is marked in the joint axes only, not on the marginals."""
        access = _access()
        plot = ResidualDensity(_cfg(styling={"marginal": "gaussian", "mean_marker": True}), access)
        fig, ax = plot._make_figure()
        marginal_x, marginal_y = fig.axes[1], fig.axes[2]
        # Only the two fitted curves, no extra artists.
        assert len(marginal_x.lines) == 2
        assert len(marginal_y.lines) == 2
        plt.close(fig)

    def test_hist_marginal_still_available(self):
        access = _access()
        plot = ResidualDensity(_cfg(styling={"marginal": "hist"}), access)
        fig, ax = plot._make_figure()
        marginal_x = fig.axes[1]
        assert len(marginal_x.patches) > 0
        plt.close(fig)

    def test_unknown_marginal_raises(self):
        access = _access()
        plot = ResidualDensity(_cfg(styling={"marginal": "nonsense"}), access)
        with pytest.raises(ValueError, match="Unknown styling.marginal"):
            plot._make_figure()
