"""Tests for the simulation module."""

from unittest.mock import MagicMock, patch

import pytest
from omegaconf import OmegaConf
from tudatpy.dynamics import environment as env
from tudatpy.dynamics import environment_setup as env_setup
from tudatpy.dynamics import propagation_setup as prop_setup
from tudatpy.math import interpolators

from orbitdet.reproducibility.runtime import RuntimeContext
from orbitdet.simulation import (
    TUDATPY_DEFAULT_INTERPOLATOR_ORDER,
    build_integrator_result_interpolator_settings,
    build_integrator_settings,
    build_translational_propagator_type,
    get_dynamical_model,
    get_environment,
    get_integrator_settings,
    get_propagator_settings,
    resolve_interpolator_order,
)


@pytest.fixture(autouse=True)
def stub_spice_initial_state():
    """Stub the SPICE ephemeris lookup used when no explicit state is given.

    ``get_propagator_settings`` sources the initial state from SPICE unless an
    explicit state is passed, so tests that do not load real kernels need this.
    Tests that assert on the SPICE call still apply their own ``@patch``, which
    takes precedence.
    """
    with patch(
        "orbitdet.simulation.propagation.spice.get_body_cartesian_state_at_epoch",
        return_value=[100000.0, 0.0, 0.0, 0.0, 5000.0, 0.0],
    ) as mock_get_state:
        yield mock_get_state


@pytest.fixture
def mock_runtime_context(tmp_path):
    """Create a mock RuntimeContext for testing."""
    ctx = MagicMock(spec=RuntimeContext)
    ctx.seed = 42
    ctx.git_commit = "abc123"
    ctx.test_mode = True
    ctx.output_dir = tmp_path
    ctx.initial_epoch = 1234567890.0
    ctx.start_epoch = 1234567890.0
    ctx.end_epoch = 1234567900.0
    return ctx


@pytest.fixture
def basic_config():
    """Create a basic configuration for testing."""
    return OmegaConf.create(
        {
            "global_frame_origin": "Neptune",
            "global_frame_orientation": "J2000",
            "bodies_to_create": {
                "Neptune": {
                    "gravity": "central",
                    "rotation_model": {
                        "type": "IAU2015",
                    },
                },
                "Triton": {
                    "ephemeris": {
                        "type": "interpolated_spice",
                        "interpolator_cadance": 300,
                        "coverage_buffer": 86400,
                    },
                },
            },
            "bodies_to_propagate": {
                "Triton": {
                    "central_body": "Neptune",
                },
            },
            "propagation": {
                "set_integrated_result": True,
            },
            "integrator": {
                "type": "RKF78",
                "fixed_step_size": 10.0,
            },
            "start_epoch": 1234567890.0,
            "end_epoch": 1234567900.0,
            "use_default_body_settings": True,
        }
    )


@pytest.fixture
def jacobson_config():
    """Create a configuration with Jacobson gravity model."""
    return OmegaConf.create(
        {
            "global_frame_origin": "Neptune",
            "global_frame_orientation": "J2000",
            "bodies_to_create": {
                "Neptune": {
                    "gravity": "Jacobson2009",
                    "rotation_model": {
                        "type": "IAU2015",
                    },
                },
                "Triton": {
                    "ephemeris": {
                        "type": "interpolated_spice",
                        "interpolator_cadance": 300,
                        "coverage_buffer": 86400,
                    },
                },
            },
            "bodies_to_propagate": {
                "Triton": {
                    "central_body": "Neptune",
                },
            },
            "propagation": {
                "set_integrated_result": True,
            },
            "integrator": {
                "type": "RKF78",
                "fixed_step_size": 10.0,
            },
            "start_epoch": 1234567890.0,
            "end_epoch": 1234567900.0,
            "use_default_body_settings": True,
        }
    )


class TestGetIntegratorSettings:
    """Tests for get_integrator_settings function."""

    def test_rkf78_integrator_creation(self, basic_config, mock_runtime_context):
        """Test successful creation of RKF78 integrator."""
        settings = get_integrator_settings(basic_config, mock_runtime_context)

        assert isinstance(settings, prop_setup.integrator.IntegratorSettings)

    def test_unknown_integrator_type_raises_error(self, mock_runtime_context):
        """Test that unknown integrator type raises ValueError."""
        config = OmegaConf.create(
            {
                "integrator": {
                    "type": "UnknownIntegrator",
                    "fixed_step_size": 10.0,
                }
            }
        )

        with pytest.raises(ValueError, match="Unknown integrator type"):
            get_integrator_settings(config, mock_runtime_context)


class TestBuildIntegratorSettings:
    """Tests for the timestep-explicit build_integrator_settings factory."""

    @pytest.mark.parametrize(
        "integrator_type",
        [
            "RKF78",
            "RK4",
            "Euler",
            "RK3",
            "Ralston4",
            "RKF89",
            "RKV89",
            "RKF108",
            "RKF1210",
            "RKF1412",
            "BulirschStoer6",
            "BulirschStoer8",
            "BulirschStoer10",
        ],
    )
    def test_creates_settings_for_every_supported_type(self, integrator_type):
        settings = build_integrator_settings(3600.0, integrator_type)

        assert isinstance(settings, prop_setup.integrator.IntegratorSettings)

    def test_uses_the_explicit_timestep_not_the_config(self):
        """The whole point of the factory: the timestep argument wins."""
        config = OmegaConf.create({"integrator": {"fixed_step_size": 999.0}})

        with patch(
            "orbitdet.simulation.integration.prop_setup.integrator.runge_kutta_fixed_step"
        ) as mock_rk:
            build_integrator_settings(7200.0, "RKF78", config)

        assert mock_rk.call_args[0][0] == pytest.approx(7200.0)

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError, match="Unknown integrator type"):
            build_integrator_settings(3600.0, "NotAnIntegrator")

    def test_generic_bulirsch_stoer_requires_max_steps(self):
        with pytest.raises(ValueError, match="maximum_number_of_steps"):
            build_integrator_settings(3600.0, "BulirschStoer")

    def test_generic_bulirsch_stoer_reads_max_steps_from_config(self):
        config = OmegaConf.create({"integrator": {"maximum_number_of_steps": 6}})

        settings = build_integrator_settings(3600.0, "BulirschStoer", config)

        assert isinstance(settings, prop_setup.integrator.IntegratorSettings)


class TestBuildTranslationalPropagatorType:
    """Tests for the propagator-formulation lookup."""

    def test_resolves_known_formulations(self):
        assert build_translational_propagator_type("cowell") is not None
        assert build_translational_propagator_type("encke") is not None
        assert build_translational_propagator_type("gauss_keplerian") is not None

    def test_unknown_formulation_raises_and_lists_known_ones(self):
        with pytest.raises(ValueError, match="Unknown translational propagator"):
            build_translational_propagator_type("warp_drive")


@pytest.fixture
def mock_propagator_settings():
    """Patch ``translational`` to return a mock propagator settings object.

    ``processing_settings`` is read-only on the real TudatPy object, and older
    TudatPy builds (e.g. the ``1.0.0.dev57`` pinned in CI) do not expose
    ``interpolator_settings`` on it at all. Mocking the settings object keeps
    these tests independent of the installed TudatPy version while still
    letting us assert that the *real* interpolator settings produced by the
    factory are assigned to ``processing_settings.interpolator_settings``.
    """
    settings = MagicMock()
    settings.processing_settings = MagicMock()

    with patch(
        "orbitdet.simulation.propagation.prop_setup.propagator.translational",
        return_value=settings,
    ):
        yield settings


class TestIntegratorResultInterpolator:
    """Tests for the integrator-result interpolator wiring.

    This interpolator builds the propagated body's ephemeris whenever
    ``set_integrated_result`` is on — which is always the case in estimation,
    because the orbit determination manager forces it. It therefore fixes the
    accuracy of synthetic observations.
    """

    def test_builds_settings_for_requested_order(self):
        settings = build_integrator_result_interpolator_settings(10)

        assert isinstance(settings, interpolators.LagrangeInterpolatorSettings)

    def test_rejects_non_positive_order(self):
        with pytest.raises(ValueError, match="at least 1"):
            build_integrator_result_interpolator_settings(0)

    def test_resolve_uses_configured_order(self):
        config = OmegaConf.create({"propagation": {"interpolator_order": 10}})

        assert resolve_interpolator_order(config) == 10

    def test_resolve_falls_back_to_tudatpy_default_when_absent(self):
        """A config without the key must behave like one written before it existed."""
        config = OmegaConf.create({"propagation": {"set_integrated_result": True}})

        assert resolve_interpolator_order(config) == TUDATPY_DEFAULT_INTERPOLATOR_ORDER

    def test_resolve_treats_explicit_none_as_absent(self):
        """``interpolator_order: null`` in YAML should not raise."""
        config = OmegaConf.create({"propagation": {"interpolator_order": None}})

        assert resolve_interpolator_order(config) == TUDATPY_DEFAULT_INTERPOLATOR_ORDER

    def test_resolve_handles_missing_propagation_section(self):
        """Some dynamics configs carry no propagation section at all."""
        config = OmegaConf.create({"start_date": "2020-01-01"})

        assert resolve_interpolator_order(config) == TUDATPY_DEFAULT_INTERPOLATOR_ORDER

    def test_get_propagator_settings_applies_the_configured_order(
        self,
        mock_propagator_settings,
        basic_config,
        mock_runtime_context,
    ):
        """The order must actually land on processing_settings."""
        basic_config.propagation.interpolator_order = 10

        # Spy on the factory: ``LagrangeInterpolatorSettings`` exposes no
        # readable order and defines no Python __eq__, so the argument it is
        # called with is the only faithful way to read the value back.
        with patch(
            "orbitdet.simulation.propagation.build_integrator_result_interpolator_settings",
            wraps=build_integrator_result_interpolator_settings,
        ) as spy:
            get_propagator_settings(
                basic_config, mock_runtime_context, MagicMock(), MagicMock(), []
            )

        assert spy.call_args[0][0] == 10
        applied = mock_propagator_settings.processing_settings
        assert isinstance(applied.interpolator_settings, interpolators.LagrangeInterpolatorSettings)

    def test_default_order_is_applied_when_unset(
        self,
        mock_propagator_settings,
        basic_config,
        mock_runtime_context,
    ):
        with patch(
            "orbitdet.simulation.propagation.build_integrator_result_interpolator_settings",
            wraps=build_integrator_result_interpolator_settings,
        ) as spy:
            get_propagator_settings(
                basic_config, mock_runtime_context, MagicMock(), MagicMock(), []
            )

        assert spy.call_args[0][0] == TUDATPY_DEFAULT_INTERPOLATOR_ORDER

    def test_get_propagator_settings_forwards_different_orders(
        self,
        mock_propagator_settings,
        basic_config,
        mock_runtime_context,
    ):
        """Changing the config must change the order passed to the factory."""
        with patch(
            "orbitdet.simulation.propagation.build_integrator_result_interpolator_settings",
            wraps=build_integrator_result_interpolator_settings,
        ) as spy:
            basic_config.propagation.interpolator_order = 10
            get_propagator_settings(
                basic_config, mock_runtime_context, MagicMock(), MagicMock(), []
            )
            assert spy.call_args[0][0] == 10

            basic_config.propagation.interpolator_order = 12
            get_propagator_settings(
                basic_config, mock_runtime_context, MagicMock(), MagicMock(), []
            )
            assert spy.call_args[0][0] == 12

    def test_default_order_logged_when_unset(
        self,
        mock_propagator_settings,
        basic_config,
        mock_runtime_context,
        caplog,
    ):
        """The default must be announced, not silent."""
        with caplog.at_level("INFO"):
            get_propagator_settings(
                basic_config, mock_runtime_context, MagicMock(), MagicMock(), []
            )

        assert "TudatPy default" in caplog.text
        assert f"Lagrange-{TUDATPY_DEFAULT_INTERPOLATOR_ORDER}" in caplog.text

    def test_override_is_logged_as_such(
        self,
        mock_propagator_settings,
        basic_config,
        mock_runtime_context,
        caplog,
    ):
        basic_config.propagation.interpolator_order = 12

        with caplog.at_level("INFO"):
            get_propagator_settings(
                basic_config, mock_runtime_context, MagicMock(), MagicMock(), []
            )

        assert "overriding" in caplog.text
        assert "Lagrange-12" in caplog.text


class TestGetDynamicalModel:
    """Tests for get_dynamical_model function."""

    @patch("orbitdet.simulation.dynamics.prop_setup.create_acceleration_models")
    def test_central_gravity_model(self, mock_create_accel, basic_config, mock_runtime_context):
        """Test creation of central gravity model."""
        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_create_accel.return_value = {"Triton": {"Neptune": []}}

        result = get_dynamical_model(basic_config, mock_runtime_context, mock_bodies)

        assert mock_create_accel.called
        assert result == {"Triton": {"Neptune": []}}

    @patch("orbitdet.simulation.dynamics.prop_setup.create_acceleration_models")
    def test_jacobson_gravity_model(self, mock_create_accel, jacobson_config, mock_runtime_context):
        """Test creation of Jacobson2009 gravity model."""
        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_create_accel.return_value = {"Triton": {"Neptune": []}}

        result = get_dynamical_model(jacobson_config, mock_runtime_context, mock_bodies)

        assert mock_create_accel.called
        assert result == {"Triton": {"Neptune": []}}

    @patch("orbitdet.simulation.dynamics.prop_setup.create_acceleration_models")
    def test_nested_gravity_type_builds_accelerations(
        self, mock_create_accel, mock_runtime_context
    ):
        """Gravity given as a mapping with an explicit ``type`` is honoured.

        Regression test: the configs migrated to ``gravity: {type: ...}`` while
        this module still matched against the bare string, so every acceleration
        was silently dropped and Triton propagated without any acceleration
        models.
        """
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Neptune": {"gravity": {"type": "Jacobson2009"}},
                    "Triton": {"gravity": {"type": "central"}},
                    "Sun": {"gravity": {"type": "central"}},
                },
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Neptune",
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_create_accel.return_value = {"Triton": {"Neptune": []}}

        get_dynamical_model(config, mock_runtime_context, mock_bodies)

        accelerations = mock_create_accel.call_args.args[1]
        assert set(accelerations["Triton"]) == {"Neptune", "Sun"}

    @patch("orbitdet.simulation.dynamics.prop_setup.create_acceleration_models")
    def test_nested_jacobson_for_non_neptune_raises_error(
        self, mock_create_accel, mock_runtime_context
    ):
        """The Jacobson guard also applies to the nested ``type`` form."""
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Sun": {"gravity": {"type": "Jacobson2009"}},
                    "Triton": {"gravity": {"type": "central"}},
                },
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Sun",
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)

        with pytest.raises(RuntimeError, match="only defined for Neptune"):
            get_dynamical_model(config, mock_runtime_context, mock_bodies)

    @patch("orbitdet.simulation.dynamics.prop_setup.create_acceleration_models")
    def test_contributes_acceleration_false_is_not_a_perturber(
        self, mock_create_accel, mock_runtime_context
    ):
        """A body flagged ``contributes_acceleration: false`` is a passive reference.

        Such a body carries a gravity field so that dependent variables
        evaluated against it use the right GM, but it must not act on anything.
        Without the flag a reference twin of the propagated body (same
        ephemeris, so zero separation) would produce a 0/0 point-mass
        acceleration and the propagation would terminate with NaN.
        """
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Neptune": {"gravity": {"type": "central"}},
                    "Triton": {"gravity": {"type": "central"}},
                    "Triton Spice": {
                        "contributes_acceleration": False,
                        "gravity": {
                            "type": "central_explicit",
                            "gravitational_parameter": 1.428495462910464e12,
                        },
                    },
                },
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Neptune",
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_create_accel.return_value = {"Triton": {"Neptune": []}}

        get_dynamical_model(config, mock_runtime_context, mock_bodies)

        accelerations = mock_create_accel.call_args.args[1]
        assert "Triton Spice" not in accelerations["Triton"]
        assert set(accelerations["Triton"]) == {"Neptune"}

    @patch("orbitdet.simulation.dynamics.prop_setup.create_acceleration_models")
    def test_contributes_acceleration_defaults_to_true(
        self, mock_create_accel, mock_runtime_context
    ):
        """Omitting the flag keeps the body as a perturber."""
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Neptune": {"gravity": {"type": "central"}},
                    "Triton": {"gravity": {"type": "central"}},
                    "Sun": {"gravity": {"type": "central"}},
                },
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Neptune",
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_create_accel.return_value = {"Triton": {"Neptune": []}}

        get_dynamical_model(config, mock_runtime_context, mock_bodies)

        accelerations = mock_create_accel.call_args.args[1]
        assert set(accelerations["Triton"]) == {"Neptune", "Sun"}

    @patch("orbitdet.simulation.dynamics.prop_setup.create_acceleration_models")
    def test_central_explicit_builds_point_mass_acceleration(
        self, mock_create_accel, mock_runtime_context
    ):
        """``central_explicit`` is a real gravity model, not just a field.

        It differs from ``central`` only in where the GM comes from, so it must
        produce the same point-mass acceleration when the body does act.
        """
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Neptune": {"gravity": {"type": "central"}},
                    "Triton": {"gravity": {"type": "central"}},
                    "Sun": {
                        "gravity": {
                            "type": "central_explicit",
                            "gravitational_parameter": 1.32712440018e20,
                        },
                    },
                },
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Neptune",
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_create_accel.return_value = {"Triton": {"Neptune": []}}

        get_dynamical_model(config, mock_runtime_context, mock_bodies)

        accelerations = mock_create_accel.call_args.args[1]
        assert set(accelerations["Triton"]) == {"Neptune", "Sun"}

    @patch("orbitdet.simulation.dynamics.prop_setup.create_acceleration_models")
    def test_spherical_harmonic_augmented_builds_acceleration(
        self, mock_create_accel, mock_runtime_context
    ):
        """``spherical_harmonic_augmented`` must produce Neptune's acceleration.

        Regression test: the type was handled in ``environment.py`` but missing
        from this dispatch, so Neptune silently contributed no acceleration and
        Triton propagated as if the planet were absent.
        """
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Neptune": {"gravity": {"type": "spherical_harmonic_augmented"}},
                    "Triton": {"gravity": {"type": "central"}},
                },
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Neptune",
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_create_accel.return_value = {"Triton": {"Neptune": []}}

        get_dynamical_model(config, mock_runtime_context, mock_bodies)

        accelerations = mock_create_accel.call_args.args[1]
        assert "Neptune" in accelerations["Triton"]

    def test_propagate_body_not_in_creation_list_raises_error(self, mock_runtime_context):
        """Test that propagating undefined body raises RuntimeError."""
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Neptune": {"gravity": "central"},
                },
                "bodies_to_propagate": {
                    "UndefinedBody": {
                        "central_body": "Neptune",
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)

        with pytest.raises(
            RuntimeError, match="Cannot propagate UndefinedBody because it is not defined"
        ):
            get_dynamical_model(config, mock_runtime_context, mock_bodies)

    def test_jacobson_for_non_neptune_raises_error(self, mock_runtime_context):
        """Test that Jacobson model only works with Neptune."""
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Sun": {"gravity": "Jacobson2009"},
                    "Triton": {"gravity": "central"},
                },
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Sun",
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)

        with pytest.raises(RuntimeError, match="only defined for Neptune"):
            get_dynamical_model(config, mock_runtime_context, mock_bodies)

    @patch("orbitdet.simulation.dynamics.prop_setup.create_acceleration_models")
    def test_direct_tidal_dissipation_from_inverse_quality_factor(
        self, mock_create_accel, mock_runtime_context
    ):
        """Configured tidal dissipation is attached to the propagated body."""
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Neptune": {"gravity": "central"},
                    "Triton": {"gravity": "central"},
                },
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Neptune",
                        "accelerations": [
                            {
                                "type": "direct_tidal_dissipation_inv_quality",
                                "k2_love_number": 1.27,
                                "inverse_tidal_quality_factor": 0.01,
                                "tidal_period": 64817.0,
                                "use_tide_raised_on_planet": True,
                                "include_direct_radial_component": False,
                            }
                        ],
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_create_accel.return_value = {"Triton": {"Neptune": []}}

        get_dynamical_model(config, mock_runtime_context, mock_bodies)

        accelerations = mock_create_accel.call_args[0][1]
        triton_accels = accelerations["Triton"]["Neptune"]
        assert any(
            isinstance(a, prop_setup.acceleration.DirectTidalDissipationAccelerationSettings)
            for a in triton_accels
        )

    @patch("orbitdet.simulation.dynamics.prop_setup.create_acceleration_models")
    def test_direct_tidal_dissipation_from_time_lag(self, mock_create_accel, mock_runtime_context):
        """Configured tidal dissipation also supports the time-lag parameterisation."""
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Neptune": {"gravity": "central"},
                    "Triton": {"gravity": "central"},
                },
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Neptune",
                        "accelerations": [
                            {
                                "type": "direct_tidal_dissipation_time_lag",
                                "k2_love_number": 1.27,
                                "time_lag": 100.0,
                            }
                        ],
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_create_accel.return_value = {"Triton": {"Neptune": []}}

        get_dynamical_model(config, mock_runtime_context, mock_bodies)

        accelerations = mock_create_accel.call_args[0][1]
        triton_accels = accelerations["Triton"]["Neptune"]
        assert any(
            isinstance(a, prop_setup.acceleration.DirectTidalDissipationAccelerationSettings)
            for a in triton_accels
        )

    def test_direct_tidal_dissipation_missing_field_raises(self, mock_runtime_context):
        """A missing required acceleration field raises a clear error."""
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Neptune": {"gravity": "central"},
                    "Triton": {"gravity": "central"},
                },
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Neptune",
                        "accelerations": [
                            {
                                "type": "direct_tidal_dissipation_inv_quality",
                                "inverse_tidal_quality_factor": 0.01,
                                "tidal_period": 64817.0,
                            }
                        ],
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)

        with pytest.raises(ValueError, match="k2_love_number"):
            get_dynamical_model(config, mock_runtime_context, mock_bodies)

    def test_unknown_acceleration_type_raises(self, mock_runtime_context):
        """An unknown acceleration type raises a clear error."""
        config = OmegaConf.create(
            {
                "bodies_to_create": {
                    "Neptune": {"gravity": "central"},
                    "Triton": {"gravity": "central"},
                },
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Neptune",
                        "accelerations": [{"type": "not_a_real_acceleration"}],
                    },
                },
            }
        )
        mock_bodies = MagicMock(spec=env.SystemOfBodies)

        with pytest.raises(ValueError, match="Unknown acceleration type"):
            get_dynamical_model(config, mock_runtime_context, mock_bodies)


class TestGetEnvironment:
    """Tests for get_environment function."""

    @patch("orbitdet.simulation.environment.spice")
    @patch("orbitdet.simulation.environment.env_setup.create_system_of_bodies")
    @patch("orbitdet.simulation.environment.env_setup.get_default_body_settings")
    def test_environment_creation_with_central_gravity(
        self,
        mock_get_defaults,
        mock_create_bodies,
        mock_spice,
        basic_config,
        mock_runtime_context,
    ):
        """Test successful environment creation with central gravity."""
        mock_spice.get_body_gravitational_parameter.return_value = 6.836529e15

        mock_body_settings = MagicMock(spec=env_setup.BodyListSettings)
        mock_body_settings.get = MagicMock(return_value=MagicMock())
        mock_body_settings.add_empty_settings = MagicMock()
        mock_get_defaults.return_value = mock_body_settings

        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_bodies.list_of_bodies = MagicMock(return_value=[])
        mock_create_bodies.return_value = mock_bodies

        result = get_environment(basic_config, mock_runtime_context)

        assert result == mock_bodies
        assert mock_get_defaults.called
        assert mock_create_bodies.called

    @patch("orbitdet.simulation.environment.spice")
    @patch("orbitdet.simulation.environment.env_setup.create_system_of_bodies")
    @patch("orbitdet.simulation.environment.env_setup.get_default_body_settings")
    def test_environment_creation_with_jacobson_gravity(
        self,
        mock_get_defaults,
        mock_create_bodies,
        mock_spice,
        jacobson_config,
        mock_runtime_context,
    ):
        """Test environment creation with Jacobson2009 gravity model."""
        mock_spice.get_body_gravitational_parameter.return_value = 6.836529e15
        mock_spice.get_body_properties.return_value = [24764, 24764, 24341]

        mock_body_settings = MagicMock(spec=env_setup.BodyListSettings)
        mock_body_settings.get = MagicMock(return_value=MagicMock())
        mock_body_settings.add_empty_settings = MagicMock()
        mock_get_defaults.return_value = mock_body_settings

        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_bodies.list_of_bodies = MagicMock(return_value=[])
        mock_create_bodies.return_value = mock_bodies

        result = get_environment(jacobson_config, mock_runtime_context)

        assert result == mock_bodies

    @patch("orbitdet.simulation.environment.spice")
    @patch("orbitdet.simulation.environment.env_setup.create_system_of_bodies")
    @patch("orbitdet.simulation.environment.env_setup.get_default_body_settings")
    def test_environment_returns_created_system_of_bodies(
        self,
        mock_get_defaults,
        mock_create_bodies,
        mock_spice,
        basic_config,
        mock_runtime_context,
    ):
        """Test that get_environment returns the created system of bodies."""
        mock_spice.get_body_gravitational_parameter.return_value = 6.836529e15

        mock_body_settings = MagicMock(spec=env_setup.BodyListSettings)
        mock_body_settings.get = MagicMock(return_value=MagicMock())
        mock_body_settings.add_empty_settings = MagicMock()
        mock_get_defaults.return_value = mock_body_settings

        mock_bodies = MagicMock(spec=env.SystemOfBodies)
        mock_bodies.list_of_bodies = MagicMock(return_value=[])
        mock_create_bodies.return_value = mock_bodies

        result = get_environment(basic_config, mock_runtime_context)

        # Verify returned object is the created system
        assert result is mock_bodies
        mock_create_bodies.assert_called_once_with(mock_body_settings)


class TestResolveGravitationalParameter:
    """Tests for the config-first GM resolution used by the ring model."""

    def test_config_value_is_used_as_is(self):
        """Config GMs are in SI and are returned unchanged.

        Regression test: the value was once used unconverted while the config
        was in km^3/s^2, making every perturbing moon 1e-9 too light so the
        J2/J4 augmentation was a no-op.  The config is now SI, so no scaling
        may be applied here.
        """
        from orbitdet.simulation.environment import _resolve_gravitational_parameter

        parameters = OmegaConf.create({"gravitational_parameter": 2.5886e9})
        assert _resolve_gravitational_parameter("Proteus", parameters) == pytest.approx(2.5886e9)

    @patch("orbitdet.simulation.environment.spice")
    def test_missing_config_value_falls_back_to_spice(self, mock_spice):
        """Without a configured GM the SPICE value is used unchanged."""
        from orbitdet.simulation.environment import _resolve_gravitational_parameter

        mock_spice.get_body_gravitational_parameter.return_value = 2.583422379120727e9
        parameters = OmegaConf.create({"semimajor_axis": 117647000})

        assert _resolve_gravitational_parameter("Proteus", parameters) == pytest.approx(
            2.583422379120727e9
        )
        mock_spice.get_body_gravitational_parameter.assert_called_once_with("Proteus")


class TestGetPropagatorSettings:
    """Tests for get_propagator_settings function."""

    @patch("orbitdet.simulation.propagation.spice.get_body_cartesian_state_at_epoch")
    @patch("orbitdet.simulation.propagation.prop_setup.propagator.translational")
    def test_propagator_creation_takes_state_from_spice(
        self,
        mock_translational,
        mock_get_state,
        basic_config,
        mock_runtime_context,
    ):
        """Without an explicit state, the propagator uses the SPICE ephemeris."""
        mock_get_state.return_value = [100000.0, 0.0, 0.0, 0.0, 5000.0, 0.0]

        result = get_propagator_settings(  # noqa: F841
            basic_config,
            mock_runtime_context,
            MagicMock(),
            MagicMock(),
            [],
        )

        assert mock_get_state.called
        assert mock_translational.called

    @patch("orbitdet.simulation.propagation.prop_setup.propagator.translational")
    def test_propagator_uses_correct_central_bodies(
        self,
        mock_translational,
        basic_config,
        mock_runtime_context,
    ):
        """Test that propagator uses correct central bodies."""
        mock_acceleration_settings = MagicMock()
        mock_integrator_settings = MagicMock()

        with patch("orbitdet.simulation.propagation.spice.get_body_cartesian_state_at_epoch") as m:
            m.return_value = [100000.0, 0.0, 0.0, 0.0, 5000.0, 0.0]
            get_propagator_settings(
                basic_config,
                mock_runtime_context,
                mock_acceleration_settings,
                mock_integrator_settings,
                [],
            )

        call_kwargs = mock_translational.call_args[1]  # noqa: F841

        # Verify translational called with correct parameters
        assert mock_translational.called

    @patch("orbitdet.simulation.propagation.spice.get_body_cartesian_state_at_epoch")
    @patch("orbitdet.simulation.propagation.prop_setup.propagator.translational")
    def test_propagator_includes_multiple_propagated_bodies(
        self,
        mock_translational,
        mock_get_state,
        basic_config,
        mock_runtime_context,
    ):
        """Test propagator with multiple bodies."""
        config = OmegaConf.create(
            {
                "global_frame_orientation": "J2000",
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Neptune",
                    },
                    "Proteus": {
                        "central_body": "Neptune",
                    },
                },
                "propagation": {
                    "set_integrated_result": True,
                },
            }
        )
        mock_get_state.return_value = [100000.0, 0.0, 0.0, 0.0, 5000.0, 0.0]

        mock_acceleration_settings = MagicMock()
        mock_integrator_settings = MagicMock()

        get_propagator_settings(
            config,
            mock_runtime_context,
            mock_acceleration_settings,
            mock_integrator_settings,
            [],
        )

        assert mock_translational.called
        # One SPICE lookup per propagated body.
        assert mock_get_state.call_count == 2

    @patch("orbitdet.simulation.propagation.spice.get_body_cartesian_state_at_epoch")
    @patch("orbitdet.simulation.propagation.prop_setup.propagator.translational")
    def test_propagator_formulation_is_passed_through(
        self,
        mock_translational,
        mock_get_state,
        basic_config,
        mock_runtime_context,
    ):
        """The propagator formulation must reach the tudatpy call."""
        mock_get_state.return_value = [100000.0, 0.0, 0.0, 0.0, 5000.0, 0.0]
        get_propagator_settings(
            basic_config,
            mock_runtime_context,
            MagicMock(),
            MagicMock(),
            [],
            propagator_type="encke",
        )

        kwargs = mock_translational.call_args[1]
        assert kwargs["propagator"] is prop_setup.propagator.TranslationalPropagatorType.encke

    @patch("orbitdet.simulation.propagation.spice.get_body_cartesian_state_at_epoch")
    @patch("orbitdet.simulation.propagation.prop_setup.propagator.translational")
    def test_default_propagator_formulation_is_cowell(
        self,
        mock_translational,
        mock_get_state,
        basic_config,
        mock_runtime_context,
    ):
        mock_get_state.return_value = [100000.0, 0.0, 0.0, 0.0, 5000.0, 0.0]
        get_propagator_settings(
            basic_config,
            mock_runtime_context,
            MagicMock(),
            MagicMock(),
            [],
        )

        kwargs = mock_translational.call_args[1]
        assert kwargs["propagator"] is prop_setup.propagator.TranslationalPropagatorType.cowell

    def test_unknown_propagator_formulation_raises(
        self,
        basic_config,
        mock_runtime_context,
    ):
        with patch("orbitdet.simulation.propagation.spice.get_body_cartesian_state_at_epoch") as m:
            m.return_value = [100000.0, 0.0, 0.0, 0.0, 5000.0, 0.0]
            with pytest.raises(ValueError, match="Unknown translational propagator"):
                get_propagator_settings(
                    basic_config,
                    mock_runtime_context,
                    MagicMock(),
                    MagicMock(),
                    [],
                    propagator_type="not_a_propagator",
                )

    @patch("orbitdet.simulation.propagation.prop_setup.propagator.translational")
    def test_explicit_initial_state_is_passed_verbatim(
        self,
        mock_translational,
        basic_config,
        mock_runtime_context,
    ):
        """An explicit initial state must be forwarded unchanged.

        This is what lets the combination validator start both runs from the
        identical state, so the difference is pure integration error.
        """
        state = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

        get_propagator_settings(
            basic_config,
            mock_runtime_context,
            MagicMock(),
            MagicMock(),
            [],
            initial_state=state,
        )

        args = mock_translational.call_args[0]
        assert list(args[3]) == state

    @patch("orbitdet.simulation.propagation.spice.get_body_cartesian_state_at_epoch")
    @patch("orbitdet.simulation.propagation.prop_setup.propagator.translational")
    def test_configured_initial_state_is_used_instead_of_spice(
        self,
        mock_translational,
        mock_get_state,
        basic_config,
        mock_runtime_context,
    ):
        """A body's ``initial_state`` config entry replaces the SPICE lookup."""
        state = [136840855.0, -65847864.0, -320611661.0, -3620.576, -2231.892, -1086.935]
        basic_config.bodies_to_propagate.Triton.initial_state = state

        get_propagator_settings(
            basic_config,
            mock_runtime_context,
            MagicMock(),
            MagicMock(),
            [],
        )

        mock_get_state.assert_not_called()
        assert list(mock_translational.call_args[0][3]) == state

    @patch("orbitdet.simulation.propagation.spice.get_body_cartesian_state_at_epoch")
    @patch("orbitdet.simulation.propagation.prop_setup.propagator.translational")
    def test_configured_initial_state_is_coerced_to_float(
        self,
        mock_translational,
        mock_get_state,
        basic_config,
        mock_runtime_context,
    ):
        """OmegaConf may hand back ints; tudatpy needs a float state vector."""
        basic_config.bodies_to_propagate.Triton.initial_state = [1, 2, 3, 4, 5, 6]

        get_propagator_settings(
            basic_config,
            mock_runtime_context,
            MagicMock(),
            MagicMock(),
            [],
        )

        state = list(mock_translational.call_args[0][3])
        assert state == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        assert all(isinstance(value, float) for value in state)

    @patch("orbitdet.simulation.propagation.spice.get_body_cartesian_state_at_epoch")
    @patch("orbitdet.simulation.propagation.prop_setup.propagator.translational")
    def test_configured_initial_state_mixes_with_spice_per_body(
        self,
        mock_translational,
        mock_get_state,
        mock_runtime_context,
    ):
        """Bodies without a configured state still fall back to SPICE."""
        config = OmegaConf.create(
            {
                "global_frame_orientation": "J2000",
                "bodies_to_propagate": {
                    "Triton": {
                        "central_body": "Neptune",
                        "initial_state": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    },
                    "Proteus": {
                        "central_body": "Neptune",
                    },
                },
                "propagation": {"set_integrated_result": True},
            }
        )
        mock_get_state.return_value = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]

        get_propagator_settings(
            config,
            mock_runtime_context,
            MagicMock(),
            MagicMock(),
            [],
        )

        # Only Proteus needs SPICE.
        assert mock_get_state.call_count == 1
        assert mock_get_state.call_args[1]["target_body_name"] == "Proteus"
        assert list(mock_translational.call_args[0][3]) == [
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
        ]

    @patch("orbitdet.simulation.propagation.spice.get_body_cartesian_state_at_epoch")
    @patch("orbitdet.simulation.propagation.prop_setup.propagator.translational")
    def test_explicit_initial_state_overrides_configured_state(
        self,
        mock_translational,
        mock_get_state,
        basic_config,
        mock_runtime_context,
    ):
        """The explicit argument wins over the config, for the combination validator."""
        basic_config.bodies_to_propagate.Triton.initial_state = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        explicit = [9.0, 9.0, 9.0, 9.0, 9.0, 9.0]

        get_propagator_settings(
            basic_config,
            mock_runtime_context,
            MagicMock(),
            MagicMock(),
            [],
            initial_state=explicit,
        )

        mock_get_state.assert_not_called()
        assert list(mock_translational.call_args[0][3]) == explicit


class TestModuleExports:
    """Tests for module-level exports."""

    def test_all_functions_exported(self):
        """Test that all expected functions are exported."""
        from orbitdet.simulation import (
            build_integrator_settings,
            build_translational_propagator_type,
            get_dynamical_model,
            get_environment,
            get_integrator_settings,
            get_propagator_settings,
        )

        # If imports succeed, functions are available
        assert callable(get_environment)
        assert callable(get_propagator_settings)
        assert callable(get_dynamical_model)
        assert callable(get_integrator_settings)
        assert callable(build_integrator_settings)
        assert callable(build_translational_propagator_type)

    def test_all_in_all_list(self):
        """Test that __all__ exports contain expected items."""
        import orbitdet.simulation as sim_module

        expected = {
            "get_environment",
            "get_propagator_settings",
            "get_dynamical_model",
            "get_integrator_settings",
            "build_integrator_settings",
            "build_translational_propagator_type",
            "build_integrator_result_interpolator_settings",
            "resolve_interpolator_order",
            "TRANSLATIONAL_PROPAGATORS",
            "TUDATPY_DEFAULT_INTERPOLATOR_ORDER",
        }
        assert set(sim_module.__all__) == expected
