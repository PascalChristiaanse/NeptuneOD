"""Tests for the per-station residual figure configurations.

Both chapters draw one residual figure per observing station, grouped by academic
source, so the datasets measured on the same instrument can be compared against
each other.  The figures differ only in the value the config interpolates, which
makes the interpolation the thing worth pinning: a station that resolves to the
wrong ``select`` would silently draw another station's data, and a station that
fails to resolve would break the rule rather than the figure.

The two chapters are tested together because they must stay in step.  The pre-fit
figures are measured against NEP097 and the post-fit ones against the fitted
trajectory, but both slice on the same column and both name the station the same
way.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "conf"

#: The configs that draw one figure per station, keyed by ``<chapter>/<plotter>``.
CONFIGS = {
    "prefit/radec": "prefit_residuals/fig_radec_ground_based_by_observatory",
    "prefit/scatter": "prefit_residuals/fig_scatter_ground_based_by_observatory",
    "prefit/density": "prefit_residuals/fig_density_ground_based_by_observatory",
    "postfit/radec": "final_ephemeris/fig_postfit_radec_ground_based_by_observatory",
    "postfit/scatter": "final_ephemeris/fig_postfit_scatter_ground_based_by_observatory",
    "postfit/density": "final_ephemeris/fig_postfit_density_ground_based_by_observatory",
}

#: A station the label file names, and the name it gives it.
LABELLED = ("689", "Flagstaff (689)")


def _compose(config_name: str, observatory: str):
    """Compose one per-station config, isolated from any other Hydra state."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name=config_name, overrides=[f"observatory='{observatory}'"])


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_select_slices_to_the_named_station(figure: str) -> None:
    """The station override is what the query filters on."""
    cfg = _compose(CONFIGS[figure], LABELLED[0])

    assert cfg.select == f"observatory_code == '{LABELLED[0]}'"


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_series_are_the_academic_sources(figure: str) -> None:
    """Grouping by the station would draw one series once the slice is applied."""
    cfg = _compose(CONFIGS[figure], LABELLED[0])

    assert cfg.group_by == "source_set_id"
    # The legend names the source rather than printing its identifier.  The map
    # is an override for the sources the descriptor cannot cite, so it is
    # composed but partial: the rest resolve from the parsed ``reference_key``.
    assert cfg.group_labels["nm0016"] == "Observers (1990)"
    assert "nm0008" not in cfg.group_labels


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_title_names_the_station(figure: str) -> None:
    """Figures that differ only in their points need a title to tell apart."""
    cfg = _compose(CONFIGS[figure], LABELLED[0])

    # The RA/Dec plotter reads ``titles.suptitle``, the scatter ``titles.title``.
    title = cfg.titles.get("suptitle") or cfg.titles.get("title")
    assert title.startswith(LABELLED[1])
    # ``{target_name}`` is filled in by the plotter, not by Hydra.
    assert "{target_name}" in title


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_unlabelled_station_falls_back_to_its_code(figure: str) -> None:
    """A code the label file does not name still produces a figure."""
    cfg = _compose(CONFIGS[figure], "999")

    title = cfg.titles.get("suptitle") or cfg.titles.get("title")
    assert title.startswith("999 ")
    assert cfg.select == "observatory_code == '999'"


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_zero_padded_code_stays_a_string(figure: str) -> None:
    """``083`` is a string key: read as a number it would be octal 67."""
    cfg = _compose(CONFIGS[figure], "083")

    assert cfg.select == "observatory_code == '083'"
    title = cfg.titles.get("suptitle") or cfg.titles.get("title")
    assert title.startswith("Kyiv (083)")


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_palette_is_the_high_contrast_set(figure: str) -> None:
    """The figure is read on its own, so it does not match the overview's colours.

    The overview gives all twenty-two sources a colour from a long ramp; a station
    figure inheriting that ramp would arrive with colours the reader has already
    seen elsewhere, and the low-saturation neighbours are hard to tell apart at the
    five or six series a busy station has.
    """
    cfg = _compose(CONFIGS[figure], LABELLED[0])

    assert cfg.styling.palette == "okabe_ito"


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_legend_sits_below_the_axes(figure: str) -> None:
    """A panel legend of five or six citations would cover the data it describes."""
    cfg = _compose(CONFIGS[figure], LABELLED[0])

    assert cfg.legend.position == "bottom"


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_scatter_and_density_figures_are_quarter_page(figure: str) -> None:
    """The scatter and density figures are read as a set, so they sit two-up."""
    if figure.endswith("radec"):
        pytest.skip("the RA/Dec figures are full-page")

    cfg = _compose(CONFIGS[figure], LABELLED[0])

    assert cfg.figure.paper_size == "quarter_square"


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_plotter_matches_the_config_name(figure: str) -> None:
    """The name says which plotter draws it, so the two cannot drift apart."""
    cfg = _compose(CONFIGS[figure], LABELLED[0])

    expected = {
        "radec": "Residuals",
        "scatter": "ResidualScatter",
        "density": "ResidualDensity",
    }[figure.split("/")[1]]
    assert cfg.plotter == expected


def test_postfit_figures_exclude_rejected_observations() -> None:
    """The post-fit residuals describe the fit's output, so rejected rows are out."""
    for figure in ("postfit/radec", "postfit/scatter", "postfit/density"):
        cfg = _compose(CONFIGS[figure], LABELLED[0])
        assert cfg.plot_outliers is False


def test_prefit_figures_hide_the_rejected_rows() -> None:
    """The pre-fit figures show the cloud the fit worked with.

    The residuals are measured against NEP097, but the rows hidden are the ones
    the *fit* discarded: a point can be far from NEP097 and still fit the
    trajectory well, and such a point is not an outlier by the fit's own
    criterion.  The rejected rows are the subject of ``fig_outlier_rejection``.
    """
    for figure in ("prefit/radec", "prefit/scatter", "prefit/density"):
        cfg = _compose(CONFIGS[figure], LABELLED[0])
        assert cfg.plot_outliers is False


def test_prefit_figures_read_the_post_rejection_collection() -> None:
    """``plot_outliers: false`` only filters if the access layer knows the rows.

    It learns them by diffing the post-rejection collection against the one the
    residuals were computed from, so a figure that omits it filters nothing.
    """
    for figure in ("prefit/radec", "prefit/scatter", "prefit/density"):
        cfg = _compose(CONFIGS[figure], LABELLED[0])
        assert cfg.filtered_observations.endswith("filtered_observations.tudat")


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_density_figures_draw_outlines(figure: str) -> None:
    """Filled contours of several datasets blend into one patch.

    A station's datasets overlap heavily in the residual plane, so the per-station
    density figures draw outlines only: the individual shapes stay separable
    however many datasets there are, and the nesting of the iso-proportions still
    reads as density.  The overview figure keeps the filled contours, where the
    station is the cluster and there are fewer of them.
    """
    if not figure.endswith("density"):
        pytest.skip("only the density figures are outlines")

    cfg = _compose(CONFIGS[figure], LABELLED[0])

    assert cfg.styling.fill is False


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_density_figures_fit_the_marginals(figure: str) -> None:
    """The marginals draw a fitted normal rather than binned bars.

    A histogram's shape moves with the bin count and a sparse cluster reads as a
    few tall bars; the fitted curve is the same whatever the binning, and its
    width is the dataset's own scatter, which is what makes two spreads
    comparable.
    """
    if not figure.endswith("density"):
        pytest.skip("only the density figures fit the marginals")

    cfg = _compose(CONFIGS[figure], LABELLED[0])

    assert cfg.styling.marginal == "gaussian"


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_density_figures_use_sigma_bands(figure: str) -> None:
    """The contours mean a fixed enclosed mass, not an arbitrary level.

    The inherited ``levels: 8`` spaces eight contours evenly between ``thresh``
    and 1, so which contour is which depends on the sample and two figures cannot
    be compared.  A sigma band is a fixed enclosed mass of a 2D Gaussian, so the
    same contour means the same thing in every figure.
    """
    if not figure.endswith("density"):
        pytest.skip("only the density figures use sigma bands")

    cfg = _compose(CONFIGS[figure], LABELLED[0])

    assert list(cfg.styling.levels) == [0.3935, 0.8647, 0.9889]
    assert cfg.styling.mean_marker is True


@pytest.mark.parametrize("figure", sorted(CONFIGS))
def test_density_figures_scale_to_the_contours(figure: str) -> None:
    """A few outliers must not shrink the contours into a patch.

    The contours describe the bulk of a dataset, so the axes are scaled to them
    rather than to the data.  The marginals share their axes with the joint, so
    they narrow to the same window.
    """
    if not figure.endswith("density"):
        pytest.skip("only the density figures scale to the contours")

    cfg = _compose(CONFIGS[figure], LABELLED[0])

    assert cfg.axes.limits == "contours"
    assert cfg.axes.limits_pad > 0
