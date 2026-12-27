"""Tests for the shared ``legend.enabled`` / ``legend.position`` options.

Every plotter routes its legend through :mod:`orbitdet.visualization.base`, so
the behaviour is checked once here against a bare axes rather than repeated for
each figure.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from orbitdet.visualization.base import (  # noqa: E402
    DEFAULT_LEGEND_POSITION,
    LEGEND_POSITIONS,
    add_axes_legend,
    add_figure_legend,
    finalize_layout,
    legend_enabled,
    legend_position,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _axes():
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0], label="first")
    ax.plot([0.0, 1.0], [1.0, 0.0], label="second")
    return fig, ax


# -- config readers ---------------------------------------------------------


def test_legend_is_enabled_by_default():
    assert legend_enabled(OmegaConf.create({})) is True


def test_legend_can_be_disabled():
    assert legend_enabled(OmegaConf.create({"legend": {"enabled": False}})) is False


def test_position_defaults_to_panel():
    assert legend_position(OmegaConf.create({})) == DEFAULT_LEGEND_POSITION
    assert DEFAULT_LEGEND_POSITION == "panel"


def test_position_accepts_bottom():
    assert legend_position(OmegaConf.create({"legend": {"position": "bottom"}})) == "bottom"


def test_position_rejects_unknown_value():
    cfg = OmegaConf.create({"legend": {"position": "left"}})
    with pytest.raises(ValueError, match="Unknown legend position"):
        legend_position(cfg)


def test_known_positions_are_the_documented_pair():
    assert set(LEGEND_POSITIONS) == {"panel", "bottom"}


# -- drawing ----------------------------------------------------------------


def test_disabled_legend_draws_nothing():
    fig, ax = _axes()
    add_axes_legend(ax, OmegaConf.create({"legend": {"enabled": False}}))

    assert ax.get_legend() is None
    assert not fig.legends


def test_panel_position_keeps_the_legend_on_the_axes():
    fig, ax = _axes()
    add_axes_legend(ax, OmegaConf.create({"legend": {"position": "panel"}}))

    assert ax.get_legend() is not None
    assert not fig.legends


def test_bottom_position_moves_the_legend_off_the_axes():
    fig, ax = _axes()
    add_axes_legend(ax, OmegaConf.create({"legend": {"position": "bottom"}}))

    assert ax.get_legend() is None
    assert len(fig.legends) == 1
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert labels == ["first", "second"]


def test_bottom_legend_sits_below_the_axes():
    fig, ax = _axes()
    add_axes_legend(ax, OmegaConf.create({"legend": {"position": "bottom"}}))
    fig.canvas.draw()

    legend = fig.legends[0]
    assert legend.get_window_extent().y1 <= ax.get_window_extent().y0


def test_bottom_legend_is_centred_on_the_figure():
    fig, ax = _axes()
    add_axes_legend(ax, OmegaConf.create({"legend": {"position": "bottom"}}))
    fig.canvas.draw()

    legend = fig.legends[0].get_window_extent()
    assert legend.x0 + legend.width / 2 == pytest.approx(fig.bbox.width / 2, abs=1.0)


def test_bottom_legend_stays_inside_the_canvas():
    """The layout engine reserves room, so the legend is not clipped."""
    fig, ax = _axes()
    add_axes_legend(ax, OmegaConf.create({"legend": {"position": "bottom"}}))
    fig.canvas.draw()

    legend = fig.legends[0].get_window_extent()
    assert legend.y0 >= 0.0
    assert legend.y1 <= fig.bbox.height


def test_figure_legend_honours_the_column_count():
    fig, ax = _axes()
    add_figure_legend(
        fig,
        *ax.get_legend_handles_labels(),
        OmegaConf.create({"legend": {"ncols": 1}}),
    )

    assert len(fig.legends[0].get_texts()) == 2
    assert fig.legends[0]._ncols == 1


def test_figure_legend_without_entries_draws_nothing():
    fig, _ = plt.subplots()
    add_figure_legend(fig, [], [], OmegaConf.create({}))

    assert not fig.legends


# -- layout finalization ----------------------------------------------------


def test_finalize_layout_keeps_the_bottom_legend_clear_of_the_axis_labels():
    """The x-axis labels must not be drawn over an outside legend."""
    fig, axes = plt.subplots(2, 2, figsize=(8.27, 5.845))
    axes = axes.ravel()
    for ax in axes:
        ax.plot([0.0, 1.0], [0.0, 1.0], label="series")
        ax.set_xlabel("Epoch")
    add_figure_legend(
        fig, *axes[0].get_legend_handles_labels(), OmegaConf.create({"legend": {"ncols": 2}})
    )
    finalize_layout(fig)
    fig.canvas.draw()

    legend = fig.legends[0].get_window_extent()
    x_label = axes[2].xaxis.label.get_window_extent()
    assert x_label.y0 >= legend.y1


def test_finalize_layout_reserves_more_room_for_a_taller_legend():
    """A legend that wraps onto more rows pushes the axes further up."""
    bottoms = []
    for ncols in (1, 3):
        fig, ax = plt.subplots(figsize=(8.27, 5.845))
        for index in range(6):
            ax.plot([0.0, 1.0], [index, index], label=f"series {index}")
        ax.set_xlabel("Epoch")
        add_figure_legend(
            fig, *ax.get_legend_handles_labels(), OmegaConf.create({"legend": {"ncols": ncols}})
        )
        finalize_layout(fig)
        fig.canvas.draw()
        bottoms.append(ax.get_position().y0)
        plt.close(fig)

    assert bottoms[0] > bottoms[1]


def test_finalize_layout_keeps_the_legend_inside_the_canvas():
    fig, ax = _axes()
    add_axes_legend(ax, OmegaConf.create({"legend": {"position": "bottom"}}))
    finalize_layout(fig)
    fig.canvas.draw()

    legend = fig.legends[0].get_window_extent()
    assert legend.y0 >= 0.0
    assert legend.y1 <= fig.bbox.height


def test_finalize_layout_without_a_legend_still_lays_the_figure_out():
    fig, ax = _axes()
    finalize_layout(fig)
    fig.canvas.draw()

    assert fig.get_layout_engine() is not None
    assert not fig.legends


# -- stacked channel legends ------------------------------------------------


def _channel_groups():
    from matplotlib.lines import Line2D

    def proxy(marker, color):
        return Line2D([], [], marker=marker, color=color, linestyle="none")

    return [
        ("Source", [proxy("o", "red"), proxy("o", "blue")], ["Walker (1988)", "Stone (2000)"]),
        ("Observatory", [proxy("s", "black"), proxy("D", "black")], ["673", "689"]),
    ]


def test_legend_groups_draw_one_legend_per_channel():
    from orbitdet.visualization.base import add_figure_legend_groups

    fig, ax = _axes()
    add_figure_legend_groups(fig, _channel_groups(), OmegaConf.create({"legend": {"ncols": 2}}))

    assert len(fig.legends) == 2
    titles = [legend.get_title().get_text() for legend in fig.legends]
    assert titles == ["Source", "Observatory"]
    plt.close(fig)


def test_legend_groups_stack_without_overlapping():
    from orbitdet.visualization.base import add_figure_legend_groups

    fig, ax = _axes()
    add_figure_legend_groups(fig, _channel_groups(), OmegaConf.create({"legend": {"ncols": 2}}))
    fig.canvas.draw()

    first, second = (legend.get_window_extent() for legend in fig.legends)
    assert first.y1 <= second.y0
    assert second.y1 <= ax.get_window_extent().y0
    assert first.y0 >= 0.0
    plt.close(fig)


def test_legend_groups_keep_the_axes_on_the_page():
    """The reserved band must not push the axes off the top of the figure."""
    from orbitdet.visualization.base import add_figure_legend_groups

    fig, ax = plt.subplots(figsize=(8.27, 11.69), layout="constrained")
    ax.plot([0.0, 1.0], [0.0, 1.0], label="series")
    add_figure_legend_groups(fig, _channel_groups(), OmegaConf.create({"legend": {"ncols": 2}}))
    fig.canvas.draw()

    position = ax.get_position()
    assert position.y1 <= 1.0
    assert position.y0 >= 0.0
    plt.close(fig)


def test_legend_groups_skip_empty_channels():
    from orbitdet.visualization.base import add_figure_legend_groups

    fig, ax = _axes()
    groups = [("Source", [], []), _channel_groups()[1]]
    add_figure_legend_groups(fig, groups, OmegaConf.create({"legend": {"ncols": 2}}))

    assert len(fig.legends) == 1
    assert fig.legends[0].get_title().get_text() == "Observatory"
    plt.close(fig)


def test_legend_groups_with_one_channel_match_the_single_legend():
    from orbitdet.visualization.base import add_figure_legend_groups

    fig, ax = _axes()
    add_figure_legend_groups(fig, _channel_groups()[:1], OmegaConf.create({"legend": {"ncols": 2}}))

    assert len(fig.legends) == 1
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "Walker (1988)",
        "Stone (2000)",
    ]
    plt.close(fig)
