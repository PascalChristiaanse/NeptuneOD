"""Tests for covariance-propagation artifact path selection."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from omegaconf import OmegaConf


def _module():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location(
        "propagate_covariance", scripts / "propagate_covariance.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_archive_path_defaults_to_hydra_run_directory(tmp_path):
    module = _module()

    path = module._archive_path(OmegaConf.create({}), str(tmp_path))

    assert path == str(tmp_path / "propagated_formal_errors.npz")


def test_archive_path_can_target_fit_directory(tmp_path):
    module = _module()
    cfg = OmegaConf.create({"output_file": "../propagated_formal_errors.npz"})

    path = module._archive_path(cfg, str(tmp_path / "propagate_covariance"))

    assert path == str(tmp_path / "propagated_formal_errors.npz")
