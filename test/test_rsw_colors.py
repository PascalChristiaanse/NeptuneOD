"""Tests for the named colour palettes and the RSW colour collection."""

import pytest
from omegaconf import OmegaConf

from orbitdet.visualization.palettes import (
    DEFAULT_PALETTE,
    OKABE_ITO,
    PALETTES,
    palette,
)
from orbitdet.visualization.RSW_distance import (
    DEFAULT_COLORS,
    color_collection,
    color_for,
)


def _cfg(**styling):
    return OmegaConf.create({"styling": styling})


# -- palette ----------------------------------------------------------------


def test_default_palette_is_black():
    assert DEFAULT_PALETTE == "black"
    assert palette() == ["#000000"]


def test_okabe_ito_starts_with_the_canonical_pair():
    assert OKABE_ITO[0] == "#0072B2"
    assert OKABE_ITO[1] == "#D55E00"


def test_palette_returns_a_copy():
    """Mutating the result must not corrupt the module-level table."""
    colors = palette("okabe_ito")
    colors.append("#123456")
    assert "#123456" not in PALETTES["okabe_ito"]


def test_unknown_palette_raises():
    with pytest.raises(ValueError, match="Unknown palette 'viridis'"):
        palette("viridis")


def test_every_palette_has_at_least_one_colour():
    for name, colors in PALETTES.items():
        assert len(colors) >= 1, f"{name} is empty"


def test_multi_series_palettes_have_at_least_two_colours():
    """``black`` is deliberately a single colour; the rest must distinguish series."""
    for name, colors in PALETTES.items():
        if name == "black":
            continue
        assert len(colors) >= 2, f"{name} has fewer than two colours"


def test_palette_names_are_listed_in_the_error():
    with pytest.raises(ValueError, match="okabe_ito"):
        palette("nope")


# -- color_collection -------------------------------------------------------


def test_default_is_black():
    assert color_collection(_cfg()) == DEFAULT_COLORS


def test_palette_name_is_resolved():
    assert color_collection(_cfg(palette="okabe_ito")) == OKABE_ITO


def test_palette_takes_precedence_over_colors():
    cfg = _cfg(palette="okabe_ito", colors=["#123456"])
    assert color_collection(cfg) == OKABE_ITO


def test_explicit_colors_still_work():
    assert color_collection(_cfg(colors=["#123456", "#abcdef"])) == ["#123456", "#abcdef"]


def test_a_bare_string_is_a_one_colour_collection():
    assert color_collection(_cfg(colors="tab:blue")) == ["tab:blue"]


def test_empty_colors_raises():
    with pytest.raises(ValueError, match="at least one colour"):
        color_collection(_cfg(colors=[]))


def test_unknown_palette_in_config_raises():
    with pytest.raises(ValueError, match="Unknown palette"):
        color_collection(_cfg(palette="nope"))


# -- color_for --------------------------------------------------------------


def test_color_for_indexes_in_order():
    colors = ["a", "b", "c"]
    assert [color_for(colors, i) for i in range(3)] == ["a", "b", "c"]


def test_color_for_cycles_past_the_end():
    colors = ["a", "b"]
    assert color_for(colors, 2) == "a"
    assert color_for(colors, 3) == "b"


def test_single_colour_applies_to_every_series():
    assert {color_for(["black"], i) for i in range(5)} == {"black"}


# -- line_style_collection --------------------------------------------------

from orbitdet.visualization.RSW_distance import (  # noqa: E402
    DEFAULT_LINE_STYLES,
    line_style_collection,
    line_style_for,
)


def test_default_line_style_is_solid():
    assert DEFAULT_LINE_STYLES == ["-"]
    assert line_style_collection(_cfg()) == ["-"]


def test_named_line_styles_are_passed_through():
    cfg = _cfg(linestyles=["-", "--", ":", "-."])
    assert line_style_collection(cfg) == ["-", "--", ":", "-."]


def test_a_bare_string_is_a_one_style_collection():
    assert line_style_collection(_cfg(linestyles="--")) == ["--"]


def test_a_dash_pattern_becomes_a_matplotlib_tuple():
    """A YAML list is a dash pattern; matplotlib needs a tuple of tuples."""
    cfg = _cfg(linestyles=[[0, [7, 2]]])
    assert line_style_collection(cfg) == [(0.0, (7.0, 2.0))]


def test_a_multi_segment_dash_pattern_is_converted():
    cfg = _cfg(linestyles=[[0, [7, 2, 1, 2]]])
    assert line_style_collection(cfg) == [(0.0, (7.0, 2.0, 1.0, 2.0))]


def test_empty_linestyles_raises():
    with pytest.raises(ValueError, match="at least one style"):
        line_style_collection(_cfg(linestyles=[]))


def test_line_style_for_indexes_in_order():
    styles = ["-", "--", ":"]
    assert [line_style_for(styles, i) for i in range(3)] == ["-", "--", ":"]


def test_line_style_for_cycles_past_the_end():
    styles = ["-", "--"]
    assert line_style_for(styles, 2) == "-"
    assert line_style_for(styles, 3) == "--"


def test_single_line_style_applies_to_every_series():
    assert {line_style_for(["-"], i) for i in range(5)} == {"-"}


# -- line_width_collection --------------------------------------------------

from orbitdet.visualization.RSW_distance import (  # noqa: E402
    DEFAULT_LINEWIDTH,
    line_width_collection,
    line_width_for,
    zorder_for_width,
)


def test_default_line_width_is_the_single_value():
    assert DEFAULT_LINEWIDTH == 1.5
    assert line_width_collection(_cfg()) == [1.5]


def test_single_linewidth_is_still_honoured():
    """Figures that predate per-series widths must keep working."""
    assert line_width_collection(_cfg(linewidth=0.8)) == [0.8]


def test_linewidths_take_precedence_over_linewidth():
    cfg = _cfg(linewidth=0.8, linewidths=[3.0, 1.0])
    assert line_width_collection(cfg) == [3.0, 1.0]


def test_a_bare_number_is_a_one_width_collection():
    assert line_width_collection(_cfg(linewidths=2.5)) == [2.5]


def test_empty_linewidths_raises():
    with pytest.raises(ValueError, match="at least one width"):
        line_width_collection(_cfg(linewidths=[]))


def test_non_positive_linewidth_raises():
    with pytest.raises(ValueError, match="must be positive"):
        line_width_collection(_cfg(linewidths=[1.0, 0.0]))


def test_line_width_for_indexes_in_order():
    widths = [3.0, 1.0, 2.0]
    assert [line_width_for(widths, i) for i in range(3)] == [3.0, 1.0, 2.0]


def test_line_width_for_cycles_past_the_end():
    widths = [3.0, 1.0]
    assert line_width_for(widths, 2) == 3.0
    assert line_width_for(widths, 3) == 1.0


# -- zorder_for_width -------------------------------------------------------


def test_thicker_lines_are_drawn_behind_thinner_ones():
    """The thin line must sit on top, or the thick one buries it."""
    widths = [3.6, 0.9, 2.2]
    zorders = [zorder_for_width(widths, i) for i in range(3)]
    # Thickest (index 0) lowest, thinnest (index 1) highest.
    assert zorders[0] < zorders[2] < zorders[1]


def test_zorder_is_derived_from_width_not_index():
    """Two series sharing a width share a z-order, whatever their position."""
    widths = [0.9, 3.6, 0.9]
    assert zorder_for_width(widths, 0) == zorder_for_width(widths, 2)
    assert zorder_for_width(widths, 1) < zorder_for_width(widths, 0)


def test_zorder_stays_above_the_grid():
    """Matplotlib draws gridlines at zorder 2; the data must stay on top."""
    widths = [3.6, 0.9]
    assert all(zorder_for_width(widths, i) >= 2.0 for i in range(2))


def test_zorder_base_is_configurable():
    assert zorder_for_width([1.0], 0, base=5.0) == 5.0


def test_tol_rainbow_has_one_colour_per_ground_based_source():
    """The by-source figure gives every published dataset its own colour."""
    from orbitdet.visualization.palettes import TOL_RAINBOW

    assert len(TOL_RAINBOW) == 22
    assert len(set(TOL_RAINBOW)) == 22


def test_tol_rainbow_is_a_subset_of_tols_discrete_rainbow():
    """The entries are Tol's own 22-colour selection, not hand-picked."""
    from orbitdet.visualization.palettes import TOL_RAINBOW

    # The 29-colour ramp ``tol_colors`` 2.2 ships in ``colors.json``.
    ramp = [
        "#E8ECFB",
        "#D9CCE3",
        "#D1BBD7",
        "#CAACCB",
        "#BA8DB4",
        "#AE76A3",
        "#AA6F9E",
        "#994F88",
        "#882E72",
        "#1965B0",
        "#437DBF",
        "#5289C7",
        "#6195CF",
        "#7BAFDE",
        "#4EB265",
        "#90C987",
        "#CAE0AB",
        "#F7F056",
        "#F7CB45",
        "#F6C141",
        "#F4A736",
        "#F1932D",
        "#EE8026",
        "#E8601C",
        "#E65518",
        "#DC050C",
        "#A5170E",
        "#72190E",
        "#42150A",
    ]
    assert all(color in ramp for color in TOL_RAINBOW)
