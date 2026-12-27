"""Tests for the WeightEngine.

The WeightEngine orchestrates weighting over an ObservationCollection.
It depends on Tudat objects that must be mocked.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from orbitdet.observations.utils import get_set_identifier
from orbitdet.observations.weighting.engine import WeightEngine

RECEIVER_KEY = "receiver"


@pytest.fixture(autouse=True)
def _patch_links_receiver(monkeypatch):
    """Patch tudatpy's links.receiver so _get_set_id works with our mocks."""
    import tudatpy.estimation.observable_models_setup

    monkeypatch.setattr(
        tudatpy.estimation.observable_models_setup.links,
        "receiver",
        RECEIVER_KEY,
    )


def _default_strategy(engine):
    """The strategy a plan-driven engine applies to unmatched sets.

    ``engine.strategy`` is only set for a single-strategy engine; a plan-driven
    one builds its strategies lazily, so the default entry's strategy is what a
    test should inspect.
    """
    if engine.strategy is not None:
        return engine.strategy
    return engine._strategy_for_entry(engine.plan.default)


# ===========================================================================
# _get_set_id helper
# ===========================================================================


class TestGetSetId:
    def _make_obs_set(self, body_name="Earth", reference_point=""):
        """Create a mock observation set with link definition."""
        link_ends = {
            RECEIVER_KEY: SimpleNamespace(
                body_name=body_name,
                reference_point=reference_point,
            )
        }
        link_def = SimpleNamespace(link_ends=link_ends)
        return SimpleNamespace(link_definition=link_def)

    def test_ground_station_with_numeric_code(self):
        obs_set = self._make_obs_set(body_name="Earth", reference_point="689")
        assert get_set_identifier(obs_set) == "689"

    def test_ground_station_with_negative_code(self):
        obs_set = self._make_obs_set(body_name="Earth", reference_point="-1")
        assert get_set_identifier(obs_set) == "Earth"

    def test_spacecraft_empty_reference_point(self):
        obs_set = self._make_obs_set(body_name="Voyager 2", reference_point="")
        assert get_set_identifier(obs_set) == "Voyager 2"

    def test_no_receiver_fallback(self):
        obs_set = SimpleNamespace(link_definition=SimpleNamespace(link_ends={}))
        result = get_set_identifier(obs_set)
        assert isinstance(result, str)
        assert len(result) > 0


# ===========================================================================
# WeightEngine.from_config
# ===========================================================================


class TestWeightEngineFromConfig:
    def test_id_v2_strategy(self):
        cfg = OmegaConf.create(
            {
                "default": {"strategy": {"type": "id_v2"}},
                "min_sigma_arcsec": 0.01,
                "clustering": {
                    "levels": [{"type": "timeframe", "gap_threshold_hours": 4.0}],
                },
            }
        )
        engine = WeightEngine.from_config(cfg)
        assert _default_strategy(engine).__class__.__name__ == "IDv2Weight"

    def test_hybrid_geometric_strategy(self):
        cfg = OmegaConf.create(
            {
                "default": {"strategy": {"type": "hybrid_geometric"}},
            }
        )
        engine = WeightEngine.from_config(cfg)
        assert _default_strategy(engine).__class__.__name__ == "HybridGeometricWeight"

    def test_default_strategy(self):
        # There is no implicit default any more: a plan must say what happens to
        # unmatched observations.
        with pytest.raises(ValueError, match="no 'default' entry"):
            WeightEngine.from_config(OmegaConf.create({}))

    def test_default_min_sigma(self):
        cfg = OmegaConf.create({"default": {"strategy": {"type": "id_v2"}}})
        engine = WeightEngine.from_config(cfg)
        # Can't easily inspect private attr, but we can verify it doesn't crash
        assert engine is not None

    def test_clustering_passed_through(self):
        cfg = OmegaConf.create(
            {
                "default": {"strategy": {"type": "id_v2"}},
                "clustering": {"levels": [{"type": "section", "sections": []}]},
            }
        )
        engine = WeightEngine.from_config(cfg)
        assert engine is not None

    def test_no_clustering(self):
        cfg = OmegaConf.create({"default": {"strategy": {"type": "id_v2"}}})
        engine = WeightEngine.from_config(cfg)
        assert engine is not None

    def test_unknown_strategy_raises(self):
        cfg = OmegaConf.create({"default": {"strategy": {"type": "nonexistent"}}})
        engine = WeightEngine.from_config(cfg)
        # Strategies are built lazily, so the failure surfaces on first use.
        with pytest.raises(ValueError, match="No weight strategy registered"):
            _default_strategy(engine)

    def test_descriptor_strategy_id_v2(self):
        """Descriptor form: strategy: {type: id_v2}."""
        cfg = OmegaConf.create({"default": {"strategy": {"type": "id_v2"}}})
        engine = WeightEngine.from_config(cfg)
        assert _default_strategy(engine).__class__.__name__ == "IDv2Weight"

    def test_descriptor_strategy_layered(self):
        """Descriptor form with inline strategy kwargs (no engine edit needed)."""
        cfg = OmegaConf.create(
            {
                "default": {
                    "strategy": {
                        "type": "layered",
                        "combine": "geometric",
                        "layers": [
                            {
                                "level": "section",
                                "mode": "fixed",
                                "sigmas": {"pre_encounter": 1.0, "post_encounter": 4.0},
                            },
                            {"level": "timeframe", "mode": "rmse_descaled"},
                        ],
                    }
                },
                "clustering": {
                    "levels": [
                        {
                            "type": "section",
                            "sections": [
                                {
                                    "name": "pre_encounter",
                                    "start": -1e30,
                                    "end": -326688543.8172541,
                                },
                                {
                                    "name": "post_encounter",
                                    "start": -326688543.8172541,
                                    "end": 1e30,
                                },
                            ],
                        },
                        {"type": "timeframe", "gap_threshold_hours": 8.0},
                    ],
                },
            }
        )
        engine = WeightEngine.from_config(cfg)
        assert _default_strategy(engine).__class__.__name__ == "LayeredWeight"

    def test_descriptor_gaia_archive(self):
        cfg = OmegaConf.create(
            {
                "default": {
                    "strategy": {
                        "type": "gaia_archive",
                        "covariance_mode": "diagonal",
                        "scale": 2.0,
                    }
                }
            }
        )
        engine = WeightEngine.from_config(cfg)
        assert _default_strategy(engine).covariance_mode == "diagonal"
        assert _default_strategy(engine).scale == 2.0

    def test_default_clustering_fallback(self):
        """A top-level default clustering is used when the node has none."""
        default_clustering = OmegaConf.create(
            {"levels": [{"type": "timeframe", "gap_threshold_hours": 4.0}]}
        )
        cfg = OmegaConf.create({"default": {"strategy": {"type": "id_v2"}}})
        engine = WeightEngine.from_config(cfg, default_clustering=default_clustering)
        assert engine.plan.default.clustering is default_clustering

    def test_own_clustering_overrides_default(self):
        """A node-level clustering takes precedence over the default."""
        default_clustering = OmegaConf.create(
            {"levels": [{"type": "timeframe", "gap_threshold_hours": 4.0}]}
        )
        cfg = OmegaConf.create(
            {
                "default": {"strategy": {"type": "id_v2"}},
                "clustering": {"levels": [{"type": "timeframe", "gap_threshold_hours": 12.0}]},
            }
        )
        engine = WeightEngine.from_config(cfg, default_clustering=default_clustering)
        assert engine.plan.default.clustering is not default_clustering
        # compile_plan normalises config nodes to plain containers.
        assert engine.plan.default.clustering["levels"][0]["gap_threshold_hours"] == 12.0


# ===========================================================================
# WeightEngine.apply
# ===========================================================================


RECEIVER_KEY = "receiver"


def _make_mock_time(epoch: float):
    return SimpleNamespace(to_float=lambda: epoch)


def _make_mock_single_obs_set(
    set_id: str,
    residuals: np.ndarray,
    times: list[float],
    body_name: str = "Earth",
    reference_point: str = "689",
    observable_type: int = 1,
) -> SimpleNamespace:
    """Create a mock SingleObservationSet."""
    link_ends = {
        RECEIVER_KEY: SimpleNamespace(
            body_name=body_name,
            reference_point=reference_point,
        )
    }
    mock_times = [_make_mock_time(t) for t in times]
    return SimpleNamespace(
        residuals=residuals,
        observation_times=mock_times,
        observable_type=observable_type,
        link_definition=SimpleNamespace(link_ends=link_ends),
        set_tabulated_weights=MagicMock(),
    )


def _make_mock_collection(sets: list) -> MagicMock:
    """Create a mock ObservationCollection."""
    collection = MagicMock()
    collection.get_single_observation_sets.return_value = sets
    return collection


class TestWeightEngineApply:
    def test_single_set_single_timeframe(self):
        """Basic flow: one set, weights computed and assigned."""
        residuals = np.array([[1e-6, 2e-6], [3e-6, 4e-6]])
        times = [0.0, 3600.0]
        obs_set = _make_mock_single_obs_set("689", residuals, times)
        collection = _make_mock_collection([obs_set])

        cfg = OmegaConf.create(
            {
                "default": {"strategy": {"type": "id_v2"}},
                "clustering": {"levels": [{"type": "timeframe", "gap_threshold_hours": 4.0}]},
            }
        )
        engine = WeightEngine.from_config(cfg)
        bodies = MagicMock()

        result_collection, weights_df = engine.apply(collection, bodies)

        # Verify set_tabulated_weights was called
        obs_set.set_tabulated_weights.assert_called_once()
        call_args = obs_set.set_tabulated_weights.call_args[0][0]
        assert len(call_args) == 4  # 2 obs * 2 (RA/DEC)
        assert not np.any(np.isnan(call_args))

        # Verify DataFrame
        assert len(weights_df) == 2
        assert "weight_ra" in weights_df.columns
        assert "weight_dec" in weights_df.columns

    def test_multiple_sets(self):
        """Multiple sets are each processed independently."""
        set1 = _make_mock_single_obs_set("689", np.array([[1e-6, 2e-6]]), [0.0])
        set2 = _make_mock_single_obs_set(
            "690", np.array([[3e-6, 4e-6]]), [100.0], reference_point="690"
        )
        collection = _make_mock_collection([set1, set2])

        cfg = OmegaConf.create({"default": {"strategy": {"type": "id_v2"}}})
        engine = WeightEngine.from_config(cfg)
        bodies = MagicMock()

        _, weights_df = engine.apply(collection, bodies)

        set1.set_tabulated_weights.assert_called_once()
        set2.set_tabulated_weights.assert_called_once()
        assert len(weights_df) == 2

    def test_empty_set_skipped(self):
        """Empty observation sets should be skipped gracefully."""
        obs_set = _make_mock_single_obs_set(
            "689",
            np.empty((0, 2)),
            [],
        )
        obs_set.observation_times = []  # empty
        collection = _make_mock_collection([obs_set])

        cfg = OmegaConf.create({"default": {"strategy": {"type": "id_v2"}}})
        engine = WeightEngine.from_config(cfg)
        bodies = MagicMock()

        _, weights_df = engine.apply(collection, bodies)

        obs_set.set_tabulated_weights.assert_not_called()
        assert weights_df.empty

    def test_csv_saved_when_output_dir_provided(self, tmp_path):
        """When output_dir is provided, CSV is saved."""
        residuals = np.array([[1e-6, 2e-6]])
        times = [0.0]
        obs_set = _make_mock_single_obs_set("689", residuals, times)
        collection = _make_mock_collection([obs_set])

        cfg = OmegaConf.create({"default": {"strategy": {"type": "id_v2"}}})
        engine = WeightEngine.from_config(cfg)
        bodies = MagicMock()

        _, weights_df = engine.apply(collection, bodies, output_dir=str(tmp_path))

        csv_path = tmp_path / "observation_weights.csv"
        assert csv_path.exists()
        saved_df = pd.read_csv(csv_path)
        assert len(saved_df) == 1

    def test_no_csv_when_no_output_dir(self, tmp_path):
        """When output_dir is None, no CSV is saved."""
        residuals = np.array([[1e-6, 2e-6]])
        times = [0.0]
        obs_set = _make_mock_single_obs_set("689", residuals, times)
        collection = _make_mock_collection([obs_set])

        cfg = OmegaConf.create({"default": {"strategy": {"type": "id_v2"}}})
        engine = WeightEngine.from_config(cfg)
        bodies = MagicMock()

        engine.apply(collection, bodies, output_dir=None)

        csv_path = tmp_path / "observation_weights.csv"
        assert not csv_path.exists()

    def test_set_tabulated_weights_called_with_correct_shape(self):
        """The weight array should have shape (2 * n_obs,)."""
        residuals = np.array([[1e-6, 2e-6], [3e-6, 4e-6], [5e-6, 6e-6]])
        times = [0.0, 3600.0, 7200.0]
        obs_set = _make_mock_single_obs_set("689", residuals, times)
        collection = _make_mock_collection([obs_set])

        cfg = OmegaConf.create({"default": {"strategy": {"type": "id_v2"}}})
        engine = WeightEngine.from_config(cfg)
        bodies = MagicMock()

        engine.apply(collection, bodies)

        call_args = obs_set.set_tabulated_weights.call_args[0][0]
        assert call_args.shape == (6,)  # 3 obs * 2

    def test_hybrid_geometric_strategy(self):
        """Apply with hybrid_geometric strategy."""
        residuals = np.array([[1e-6, 2e-6], [3e-6, 4e-6]])
        times = [0.0, 3600.0]
        obs_set = _make_mock_single_obs_set("689", residuals, times)
        collection = _make_mock_collection([obs_set])

        cfg = OmegaConf.create({"default": {"strategy": {"type": "hybrid_geometric"}}})
        engine = WeightEngine.from_config(cfg)
        bodies = MagicMock()

        result_collection, weights_df = engine.apply(collection, bodies)

        obs_set.set_tabulated_weights.assert_called_once()
        assert len(weights_df) == 2
        assert weights_df["strategy"].iloc[0] == "hybrid_geometric"

    def test_logger_output(self, caplog):
        """Check that the engine logs key information."""
        import logging

        caplog.set_level(logging.INFO)

        residuals = np.array([[1e-6, 2e-6]])
        times = [0.0]
        obs_set = _make_mock_single_obs_set("689", residuals, times)
        collection = _make_mock_collection([obs_set])

        cfg = OmegaConf.create({"default": {"strategy": {"type": "id_v2"}}})
        engine = WeightEngine.from_config(cfg)
        bodies = MagicMock()

        engine.apply(collection, bodies)

        assert "WeightEngine" in caplog.text
        # A plan-driven engine logs the plan it built rather than a strategy name.
        assert "plan" in caplog.text.lower()

    def test_layered_fixed_strategy_from_config(self):
        """Fixed sigmas via the layered strategy (descriptor form)."""
        cfg = OmegaConf.create(
            {
                "default": {
                    "strategy": {
                        "type": "layered",
                        "layers": [
                            {
                                "level": "set",
                                "mode": "fixed",
                                "sigmas": {"689": {"ra": 0.15, "dec": 0.15}},
                            },
                        ],
                    }
                },
                "clustering": {"levels": [{"type": "set"}]},
            }
        )
        engine = WeightEngine.from_config(cfg)
        assert _default_strategy(engine).__class__.__name__ == "LayeredWeight"

    def test_layered_fixed_sigma_applies_weights(self):
        """A layered fixed-sigma layer should set tabulated weights via the engine."""
        residuals = np.array([[1e-6, 2e-6], [3e-6, 4e-6]])
        times = [0.0, 3600.0]
        obs_set = _make_mock_single_obs_set("689", residuals, times, reference_point="689")
        collection = _make_mock_collection([obs_set])

        cfg = OmegaConf.create(
            {
                "default": {
                    "strategy": {
                        "type": "layered",
                        "layers": [
                            {
                                "level": "set",
                                "mode": "fixed",
                                "sigmas": {"689": {"ra": 0.1, "dec": 0.2}},
                            },
                        ],
                    }
                },
                "clustering": {"levels": [{"type": "set"}]},
            }
        )
        engine = WeightEngine.from_config(cfg)
        bodies = MagicMock()

        result_collection, weights_df = engine.apply(collection, bodies)

        obs_set.set_tabulated_weights.assert_called_once()
        call_args = obs_set.set_tabulated_weights.call_args[0][0]
        assert len(call_args) == 4

        ra_sigma_rad = 0.1 * np.pi / (180 * 3600)
        dec_sigma_rad = 0.2 * np.pi / (180 * 3600)
        expected_w_ra = 1.0 / ra_sigma_rad**2
        expected_w_dec = 1.0 / dec_sigma_rad**2

        np.testing.assert_allclose(call_args[0], expected_w_ra)
        np.testing.assert_allclose(call_args[1], expected_w_dec)
        assert len(weights_df) == 2


class TestWeightEngineBlockWeights:
    def test_block_weights_applied_via_set_block_diagonal_weights(self, monkeypatch):
        """A strategy returning 2x2 blocks must use set_block_diagonal_weights."""
        residuals = np.zeros((2, 2))
        times = [0.0, 1.0]
        obs_set = _make_mock_single_obs_set("Gaia", residuals, times)
        obs_set.set_block_diagonal_weights = MagicMock()
        obs_set.concatenated_observations = np.zeros(4)
        collection = _make_mock_collection([obs_set])

        cfg = OmegaConf.create(
            {
                "default": {
                    "strategy": {
                        "type": "fixed_scan",
                        "along_scan_sigma_mas": 5.0,
                        "across_scan_sigma_mas": 200.0,
                    }
                },
                "clustering": {"levels": [{"type": "set"}]},
            }
        )
        engine = WeightEngine.from_config(cfg)
        bodies = MagicMock()

        # The scan angles reach the strategy through the set's SetView.
        fake_view = SimpleNamespace(
            scan_angles=np.zeros(2),
            frame=pd.DataFrame({"data_source": ["gaia_archive"] * 2}),
            column=lambda name: np.array(["stub"] * 2),
        )
        monkeypatch.setattr(
            "orbitdet.analysis.set_view.SetView.build",
            lambda access, set_index: fake_view,
        )
        engine.apply(collection, bodies, access=object())

        obs_set.set_block_diagonal_weights.assert_called_once()
        blocks = obs_set.set_block_diagonal_weights.call_args[0][0]
        assert len(blocks) == 2
        for block in blocks:
            assert block.shape == (2, 2)
        # Diagonal weights must NOT be applied when blocks are used.
        obs_set.set_tabulated_weights.assert_not_called()


# ===========================================================================
# Global sigma scale
# ===========================================================================


class TestGlobalSigmaScale:
    """The engine's ``sigma_scale`` multiplies every sigma the plan resolves.

    It is what the Gaia study's calibration pass uses: one factor derived from
    ``chi2 / nu`` is applied to the whole weighting, so it has to reach every
    strategy - including the ones that build their own full transit matrix - and
    it has to be reflected in the weights report the figures read.
    """

    def _engine(self, sigma_scale):
        cfg = OmegaConf.create(
            {
                "default": {"strategy": {"type": "id_v2"}},
                "clustering": {"levels": [{"type": "timeframe", "gap_threshold_hours": 4.0}]},
                "sigma_scale": sigma_scale,
            }
        )
        return WeightEngine.from_config(cfg)

    def _apply(self, sigma_scale):
        residuals = np.array([[1e-6, 2e-6], [3e-6, 4e-6]])
        obs_set = _make_mock_single_obs_set("689", residuals, [0.0, 3600.0])
        collection = _make_mock_collection([obs_set])
        _, weights_df = self._engine(sigma_scale).apply(collection, MagicMock())
        return obs_set.set_tabulated_weights.call_args[0][0], weights_df

    def test_scale_of_one_leaves_the_weights_alone(self):
        baseline, _ = self._apply(1.0)
        assert np.all(np.isfinite(baseline))

    def test_scale_divides_every_weight_by_its_square(self):
        baseline, _ = self._apply(1.0)
        scaled, _ = self._apply(2.0)
        np.testing.assert_allclose(scaled, baseline / 4.0)

    def test_scale_is_reflected_in_the_report(self):
        _, baseline = self._apply(1.0)
        _, scaled = self._apply(2.0)
        np.testing.assert_allclose(scaled["weight_ra"], baseline["weight_ra"] / 4.0)
        np.testing.assert_allclose(scaled["weight_dec"], baseline["weight_dec"] / 4.0)

    def test_non_positive_scale_is_rejected(self):
        with pytest.raises(ValueError, match="sigma_scale"):
            self._engine(0.0)

    def test_select_scopes_the_scale_to_the_matching_sets(self):
        """A factor derived from one dataset must not rescale the others."""
        residuals = np.array([[1e-6, 2e-6], [3e-6, 4e-6]])
        obs_set = _make_mock_single_obs_set("689", residuals, [0.0, 3600.0])
        collection = _make_mock_collection([obs_set])

        cfg = OmegaConf.create(
            {
                "default": {"strategy": {"type": "id_v2"}},
                "clustering": {"levels": [{"type": "timeframe", "gap_threshold_hours": 4.0}]},
                "sigma_scale": 2.0,
                "sigma_scale_select": "data_source == 'gaia_archive'",
            }
        )
        engine = WeightEngine.from_config(cfg)
        # ``SetView.build`` is stubbed to hand back the fake view, so the engine
        # sees the frame the test controls.
        import orbitdet.analysis.set_view as set_view_module

        original_build = set_view_module.SetView.build
        set_view_module.SetView.build = classmethod(lambda cls, access, index: access._view)
        try:
            self._assert_scale_is_scoped(engine, collection, obs_set)
        finally:
            set_view_module.SetView.build = original_build

    def _assert_scale_is_scoped(self, engine, collection, obs_set):
        # A view whose rows do not match the query leaves the weights alone.
        view = _FakeView(pd.DataFrame({"data_source": ["nsdb", "nsdb"]}))
        engine.apply(collection, MagicMock(), access=_FakeAccess(view, collection))
        unmatched = obs_set.set_tabulated_weights.call_args[0][0]

        # A view whose rows do match gets the scale.
        view = _FakeView(pd.DataFrame({"data_source": ["gaia_archive"] * 2}))
        engine.apply(collection, MagicMock(), access=_FakeAccess(view, collection))
        matched = obs_set.set_tabulated_weights.call_args[0][0]

        np.testing.assert_allclose(matched, unmatched / 4.0)


class _FakeView:
    """A stand-in for ``SetView`` exposing the frame and the column lookup."""

    def __init__(self, frame):
        self.frame = frame

    def column(self, name):
        return self.frame[name].to_numpy()


class _FakeAccess:
    """The slice of ``ObservationAccess`` the engine reads for a set view.

    ``SetView.build`` needs a real Tudat set, so the view is stubbed directly:
    what is under test is whether the engine consults the frame before scaling,
    not how the view is assembled.
    """

    def __init__(self, view, collection):
        self._view = view
        self.collection = collection
        self.frame = view.frame

    def observation_set(self, index):
        return self.collection.get_single_observation_sets()[index]

    def set_frame(self, index):
        return self._view.frame
