"""Tests for the residual plotters' ``styling.palette`` / ``styling.cmap`` resolver."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pytest  # noqa: E402
from matplotlib.colors import Colormap, ListedColormap  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from orbitdet.visualization.palettes import PALETTES  # noqa: E402
from orbitdet.visualization.residual_base import _colormap  # noqa: E402


def test_palette_becomes_a_listed_colormap():
    cmap = _colormap(OmegaConf.create({"styling": {"palette": "tol_muted"}}))

    assert isinstance(cmap, ListedColormap)
    assert cmap.N == len(PALETTES["tol_muted"])


def test_palette_wins_over_cmap():
    cmap = _colormap(OmegaConf.create({"styling": {"palette": "black", "cmap": "rainbow"}}))

    assert isinstance(cmap, ListedColormap)
    assert cmap.N == 1


def test_cmap_is_still_honoured():
    cmap = _colormap(OmegaConf.create({"styling": {"cmap": "rainbow"}}))

    assert isinstance(cmap, Colormap)
    assert not isinstance(cmap, ListedColormap)


def test_defaults_to_tab10():
    assert _colormap(OmegaConf.create({})).name == "tab10"


def test_unknown_palette_names_the_known_ones():
    with pytest.raises(ValueError, match="Unknown palette 'nope'.*okabe_ito"):
        _colormap(OmegaConf.create({"styling": {"palette": "nope"}}))
