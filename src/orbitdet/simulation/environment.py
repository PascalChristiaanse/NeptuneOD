import logging
import warnings

import numpy as np
from omegaconf import DictConfig
from tudatpy.dynamics import environment as env
from tudatpy.dynamics import environment_setup as env_setup
from tudatpy.interface import spice
from tudatpy.math import interpolators

from orbitdet.data.gaia import get_gaia_ephemeris
from orbitdet.data.voyager_data import build_voyager_tabulated_state_history
from orbitdet.reproducibility.runtime import RuntimeContext
from orbitdet.simulation.propagation import resolve_interpolator_order
from tudatpy import constants

logger = logging.getLogger(__name__)

# Seconds in a Julian century (36525 days). Used to convert the
# degrees-per-century rates and frequencies quoted in the IAU WGCCRE reports
# and in Jacobson (2009).
_JULIAN_CENTURY = 36525.0 * constants.JULIAN_DAY

DEFAULT_BODIES = {
    "Sun",
    "Mercury",
    "Venus",
    "Earth",
    "Moon",
    "Mars",
    # Major Martian satellites
    "Phobos",
    "Deimos",
    "Jupiter",
    # Major Galilean satellites
    "Io",
    "Europa",
    "Ganymede",
    "Callisto",
    "Saturn",
    # Major Saturnian satellites
    "Mimas",
    "Enceladus",
    "Tethys",
    "Dione",
    "Rhea",
    "Titan",
    "Iapetus",
    "Uranus",
    "Neptune",
    "Triton",
}


def get_environment(cfg: DictConfig, ctx: RuntimeContext) -> env.SystemOfBodies:
    """Factory function to create Environment instance based on configuration."""
    logger.info("Starting environment setup...")

    body_settings = _setup_body_settings_from_config(cfg)
    _configure_body_models(cfg, ctx, body_settings)
    _setup_frame_origin_ephemeris(cfg, body_settings)
    _setup_neptune_default_ephemeris(cfg, body_settings)

    logger.info("Creating system of bodies...")
    bodies = env_setup.create_system_of_bodies(body_settings)

    logger.info("Environment setup completed successfully.")
    return bodies


def _setup_body_settings_from_config(cfg: DictConfig) -> env_setup.BodyListSettings:
    """Initialize body settings from configuration."""
    logger.info("Initializing body settings from configuration...")

    bodies_to_use = set(cfg.bodies_to_create.keys()) & set(DEFAULT_BODIES)
    logger.info(f"Creating {len(bodies_to_use)} default bodies.")

    if cfg.use_default_body_settings:
        logger.info("Using default body settings for default bodies.")
        body_settings = env_setup.get_default_body_settings(
            bodies_to_use,
            cfg.global_frame_origin,
            cfg.global_frame_orientation,
        )
    else:
        logger.info("Using empty body settings for default bodies.")
        body_settings = env_setup.BodyListSettings(
            cfg.global_frame_origin, cfg.global_frame_orientation
        )
        for body_name in bodies_to_use:
            body_settings.add_empty_settings(body_name)

    # Add bodies not in default bodies but specified in config
    custom_bodies = set(cfg.bodies_to_create.keys()) - DEFAULT_BODIES
    if custom_bodies:
        logger.info(f"Adding {len(custom_bodies)} custom body/bodies: {custom_bodies}")
        for body_name in custom_bodies:
            body_settings.add_empty_settings(body_name)

    return body_settings


def _configure_body_models(
    cfg: DictConfig, ctx: RuntimeContext, body_settings: env_setup.BodyListSettings
) -> None:
    """Configure ephemeris, gravity, rotation, and shape models for all bodies."""
    logger.info(f"Configuring models for {len(cfg.bodies_to_create)} bodies...")

    for body_name, settings in cfg.bodies_to_create.items():
        _configure_ephemeris_model(cfg, ctx, body_name, settings, body_settings)
        _configure_gravity_model(cfg, body_name, settings, body_settings)
        _configure_rotation_model(cfg, body_name, settings, body_settings)
        _configure_shape_model(body_name, settings, body_settings)


def _configure_ephemeris_model(
    cfg: DictConfig,
    ctx: RuntimeContext,
    body_name: str,
    settings: DictConfig,
    body_settings: env_setup.BodyListSettings,
) -> None:
    """Configure ephemeris model for a body."""
    if "ephemeris" not in settings:
        return

    relative_to = (
        settings.ephemeris.relative_to
        if hasattr(settings.ephemeris, "relative_to")
        else cfg.global_frame_origin
    )

    ephemeris_type = settings.ephemeris.type
    logger.info(
        f"Setting ephemeris for {body_name} using {ephemeris_type} (relative to {relative_to})."
    )

    match ephemeris_type:
        case "direct_spice":
            use_body_name = getattr(settings.ephemeris, "use_body_name", body_name)
            body_settings.get(body_name).ephemeris_settings = env_setup.ephemeris.direct_spice(
                relative_to, cfg.global_frame_orientation, use_body_name
            )
        case "interpolated_spice":
            if not hasattr(settings.ephemeris, "interpolator_cadance"):
                raise ValueError(
                    f"Interpolator cadence must be specified for interpolated_spice "
                    f"ephemeris of {body_name}."
                )
            logger.info(
                f"Using interpolated SPICE for {body_name} with cadence "
                f"{settings.ephemeris.interpolator_cadance}s."
            )
            # The tabulated data only spans the propagation window plus the
            # coverage buffer.  Interrogating it outside that range silently
            # extrapolates, and a high-order Lagrange polynomial diverges
            # catastrophically there (Runge's phenomenon), producing garbage
            # states rather than an error.  Throwing at the boundary turns that
            # into a loud failure instead of a fit that never converges.
            body_settings.get(
                body_name
            ).ephemeris_settings = env_setup.ephemeris.interpolated_spice(
                ctx.start_epoch - settings.ephemeris.coverage_buffer,
                ctx.end_epoch + settings.ephemeris.coverage_buffer,
                settings.ephemeris.interpolator_cadance,
                cfg.global_frame_origin,
                cfg.global_frame_orientation,
                interpolator_settings=interpolators.lagrange_interpolation(
                    resolve_interpolator_order(cfg),
                    boundary_interpolation=interpolators.throw_exception_at_boundary,
                ),
            )
        case "tabulated_from_ancillary_file":
            dataset_name = str(getattr(settings.ephemeris, "source_dataset", "voyager"))
            voyager_cfg = getattr(getattr(cfg, "datasets", None), dataset_name, None)
            if voyager_cfg is None:
                raise ValueError(
                    f"Voyager dataset configuration '{dataset_name}' is required "
                    f"to build a tabulated ephemeris for {body_name}."
                )
            logger.info(
                f"Building tabulated ephemeris for {body_name} from {dataset_name} dataset."
            )
            state_history = build_voyager_tabulated_state_history(cfg, voyager_cfg)

            relative_to = (
                settings.ephemeris.relative_to
                if hasattr(settings.ephemeris, "relative_to")
                else cfg.global_frame_origin
            )
            if not hasattr(settings.ephemeris, "extended") or not settings.ephemeris.extended:
                body_settings.get(body_name).ephemeris_settings = env_setup.ephemeris.tabulated(
                    state_history,
                    relative_to,
                    cfg.global_frame_orientation,
                )
            else:
                logger.info(
                    f"Using extended tabulated ephemeris for {body_name} "
                    f"(extended using SPICE data)."
                )
                tabulated_settings = env_setup.ephemeris.tabulated(
                    state_history,
                    relative_to,
                    cfg.global_frame_orientation,
                )
                spice_settings = env_setup.ephemeris.direct_spice()
                ephemeris_table = {
                    # ctx.start_epoch: spice_settings,
                    min(state_history.keys()): tabulated_settings,
                    # max(state_history.keys()): spice_settings,
                }
                ephemeris_setting = env_setup.ephemeris.multi_arc_ephemeris(
                    ephemeris_table,
                    relative_to,
                    cfg.global_frame_orientation,
                    default_ephemeris_settings=spice_settings,
                )
                body_settings.get(body_name).ephemeris_settings = ephemeris_setting
        case "tabulated_from_gaia":
            source_ids = list(getattr(settings.ephemeris, "source_ids", []))
            if not source_ids:
                raise ValueError(
                    f"Gaia source_ids must be specified for tabulated_from_gaia "
                    f"ephemeris of {body_name}."
                )
            geocentric = bool(getattr(settings.ephemeris, "geocentric", False))
            filter_outcomes = bool(getattr(settings.ephemeris, "filter_outcomes", True))
            logger.info(
                f"Building tabulated ephemeris for {body_name} from Gaia source_ids "
                f"{source_ids} (geocentric={geocentric}, filter_outcomes={filter_outcomes})."
            )

            gaia_ephemeris = get_gaia_ephemeris(
                source_ids,
                geocentric=geocentric,
                filter_outcomes=filter_outcomes,
            )
            spice_settings = env_setup.ephemeris.direct_spice()
            ephemeris_table = {
                # ctx.start_epoch: spice_settings,
                441849600.000000: gaia_ephemeris,
                # max(state_history.keys()): spice_settings,
            }
            ephemeris_setting = env_setup.ephemeris.multi_arc_ephemeris(
                ephemeris_table,
                "Earth",
                cfg.global_frame_orientation,
                default_ephemeris_settings=spice_settings,
            )

            body_settings.get(body_name).ephemeris_settings = ephemeris_setting

        case _:
            raise ValueError(f"Unsupported ephemeris type for {body_name}: {ephemeris_type}")


def _resolve_gravitational_parameter(body_name: str, parameters: DictConfig) -> float:
    """Return a body's GM in m^3/s^2, preferring the config value over SPICE.

    Some bodies have no GM in the loaded kernels and no NAIF name mapping (e.g.
    Hippocamp), so ``spice.get_body_gravitational_parameter`` fails for them.
    When the config supplies ``gravitational_parameter`` it is used directly;
    otherwise the value is looked up in SPICE as before.

    Both sources are in SI, so no conversion is applied here.
    """
    configured = getattr(parameters, "gravitational_parameter", None)
    if configured is not None:
        return float(configured)
    return spice.get_body_gravitational_parameter(body_name)


def _configure_gravity_model(
    cfg: DictConfig, body_name: str, settings: DictConfig, body_settings: env_setup.BodyListSettings
) -> None:
    """Configure gravity model for a body."""
    if "gravity" not in settings:
        return

    if not hasattr(settings.gravity, "type"):
        # Emit warning that gravity must now specify type explicitly
        warnings.warn(
            f"Gravity model for {body_name} does not specify 'type'. "
            f"Defaulting to 'central' gravity. Please update your configuration.",
            DeprecationWarning,
        )

    gravity_type = getattr(settings.gravity, "type", settings.gravity)
    logger.info(f"Setting gravity model for {body_name}: {gravity_type}")

    match gravity_type:
        case "Jacobson2009":
            if body_name != "Neptune":
                raise ValueError(
                    f"Jacobson2009 gravity model is only supported for Neptune, not {body_name}."
                )
            logger.info("Configuring Jacobson 2009 spherical harmonic gravity field for Neptune.")
            _setup_gravity_neptune_jacobson2009(cfg, body_settings)
        case "central":
            logger.debug(f"Using default central gravity for {body_name}.")
            mu = spice.get_body_gravitational_parameter(body_name)
            body_settings.get(body_name).gravity_field_settings = env_setup.gravity_field.central(
                mu
            )
        case "central_explicit":
            # Central gravity with the GM given in the config rather than looked
            # up in SPICE.  Needed for bodies whose name is not a SPICE name
            # (e.g. a reference-ephemeris twin such as "Triton Spice"), which
            # cannot be resolved by ``get_body_gravitational_parameter``.
            mu = float(settings.gravity.gravitational_parameter)
            logger.debug(f"Using explicit central gravity for {body_name}: mu={mu}.")
            body_settings.get(body_name).gravity_field_settings = env_setup.gravity_field.central(
                mu
            )
        case "augmented_solar":
            logger.info(f"Augmenting Solar mass with {body_name} mass for central gravity.")
            if body_settings.get("Sun") is None:
                raise ValueError(
                    f"""Sun must be defined in bodies_to_create before augmenting """
                    f"""with {body_name} mass."""
                )
            if body_settings.get("Sun").gravity_field_settings.gravitational_parameter is None:
                raise ValueError(
                    f"""Sun's gravitational parameter must be defined before augmenting """
                    f"""with {body_name} mass."""
                )
            mu_body = spice.get_body_gravitational_parameter(body_name)
            mu_sun = body_settings.get("Sun").gravity_field_settings.gravitational_parameter
            augmented_mu = mu_sun + mu_body
            body_settings.get("Sun").gravity_field_settings.gravitational_parameter = augmented_mu
        case "spherical_harmonic_augmented":
            # Spherical harmonics with custom terms, adjusted for inner satellites using method from
            # Emel’yanov, N.V., Kanter, A.A. Orbits of new outer planetary satellites based on
            # observations. Sol Syst Res 39, 112–123 (2005). https://doi.org/10.1007/s11208-005-0027-0

            # Compute m_primary.  Each perturbing body's GM is taken from the
            # config when given, because some moons (e.g. Hippocamp) have no
            # GM in the loaded kernels and cannot be looked up by name.  The
            # primary's own GM may also be overridden, for models that quote a
            # system GM rather than the SPICE value.
            mu_primary = _resolve_gravitational_parameter(body_name, settings.gravity)
            m_primary = mu_primary / constants.GRAVITATIONAL_CONSTANT
            for perturbing_body, parameters in settings.gravity.perturbing_bodies.items():
                mu_i = _resolve_gravitational_parameter(perturbing_body, parameters)
                m_primary += mu_i / constants.GRAVITATIONAL_CONSTANT
            logger.info(f"Computed m_primary for {body_name}: {m_primary} kg")

            # Compute J2 and J4.  ``reference_radius`` and ``semimajor_axis``
            # are in metres, matching the SI units TudatPy expects.
            ref_radius = float(settings.gravity.reference_radius)
            J2 = settings.gravity.terms.J2
            J4 = settings.gravity.terms.J4
            J2_orig = J2
            J4_orig = J4
            for perturbing_body, parameters in settings.gravity.perturbing_bodies.items():
                m_i = _resolve_gravitational_parameter(perturbing_body, parameters) / (
                    constants.GRAVITATIONAL_CONSTANT
                )
                a_i = float(parameters.semimajor_axis)
                J2 += (1 / 2) * (m_i / m_primary) * ((a_i / ref_radius) ** 2)
                J4 += (-3 / 8) * (m_i / m_primary) * ((a_i / ref_radius) ** 4)
            logger.info(
                f"""Computed augmented J2 for {body_name}: {J2} (original: {J2_orig}, """
                f"""{100 * J2 / J2_orig - 100:.3e}% change)"""
            )
            logger.info(
                f"""Computed augmented J4 for {body_name}: {J4} (original: {J4_orig}, """
                f"""{100 * J4 / J4_orig - 100:.3e}% change)"""
            )
            Cbar, Sbar = compute_normalized_coefficients(J2, J4)

            # set the gravity field settings
            body_settings.get(
                body_name
            ).gravity_field_settings = env_setup.gravity_field.spherical_harmonic(
                gravitational_parameter=mu_primary,
                reference_radius=ref_radius,
                normalized_cosine_coefficients=Cbar,
                normalized_sine_coefficients=Sbar,
                associated_reference_frame="IAU_Neptune",
            )
        case _:
            raise ValueError(f"Unsupported gravity model for {body_name}: {gravity_type}")


def _configure_rotation_model(
    cfg: DictConfig, body_name: str, settings: DictConfig, body_settings: env_setup.BodyListSettings
) -> None:
    """Configure rotation model for a body."""
    if "rotation_model" not in settings:
        return

    original_frame = cfg.global_frame_orientation
    rotation_model_type = settings.rotation_model.type
    logger.info(f"Setting rotation model for {body_name}: {rotation_model_type}")

    match rotation_model_type:
        case "GCRS_to_ITRS":
            if not hasattr(settings.rotation_model, "nutation_model"):
                raise ValueError(
                    f"Nutation model must be specified for GCRS_to_ITRS rotation "
                    f"model of {body_name}."
                )
            nutation_model = settings.rotation_model.nutation_model
            match nutation_model:
                case "iau_2006":
                    logger.info(
                        f"Configuring GCRS_to_ITRS rotation with IAU 2006 nutation for {body_name}."
                    )
                    precession_nutation_theory = env_setup.rotation_model.IAUConventions.iau_2006
                case _:
                    raise ValueError(
                        f"Unsupported nutation model for {body_name}: {nutation_model}"
                    )
            body_settings.get(
                body_name
            ).rotation_model_settings = env_setup.rotation_model.gcrs_to_itrs(
                precession_nutation_theory, cfg.global_frame_orientation
            )
        case "simple_from_spice":
            if body_name != "Neptune":
                raise ValueError(
                    f"simple_from_spice rotation model is only supported for Neptune, "
                    f"not {body_name}."
                )
            logger.info("Configuring simple SPICE rotation model for Neptune.")
            body_settings.get(
                body_name
            ).rotation_model_settings = env_setup.rotation_model.simple_from_spice(
                original_frame, "IAU_Neptune", "IAU_Neptune", cfg.start_epoch
            )
        case "spice":
            logger.warning(
                f"Skipping explicit SPICE rotation model setup for {body_name}; "
                f"assuming it has been configured in get_default_body_settings."
            )
        case "IAU2015":
            if body_name != "Neptune":
                raise ValueError(
                    f"IAU2015 rotation model is only supported for Neptune, not {body_name}."
                )
            logger.info("Configuring IAU2015 rotation model for Neptune.")
            _setup_rotation_neptune_iau2015(cfg, body_settings, original_frame)
        case "Pole_Model_Jacobson2009":
            if body_name != "Neptune":
                raise ValueError(
                    f"Pole_Model_Jacobson2009 rotation model is only supported for Neptune, "
                    f"not {body_name}."
                )
            logger.info("Configuring Jacobson 2009 pole rotation model for Neptune.")
            _setup_rotation_neptune_jacobson2009(cfg, body_settings, original_frame)
        case "iau_rotation_model":
            _configure_iau_rotation_model(body_name, settings, body_settings, original_frame)
        case "jacobson_converted_iau_rotation_model":
            _configure_jacobson_converted_iau_rotation_model(
                body_name, settings, body_settings, original_frame
            )
        case _:
            raise ValueError(
                f"Unsupported rotation model type for {body_name}: {rotation_model_type}"
            )


def _configure_iau_rotation_model(
    body_name: str,
    settings: DictConfig,
    body_settings: env_setup.BodyListSettings,
    original_frame: str,
) -> None:
    """Configure an IAU-style rotation model from an explicit pole and terms.

    Units follow the source papers (the IAU WGCCRE reports): angles are in
    degrees, ``rotation_rate`` and ``pole_precession`` in degrees per day, and
    periodic-term frequencies in degrees per century. All values are converted
    to radians / radians per second here.

    The pole is given directly through ``nominal_pole`` (``[alpha_0, delta_0]``)
    plus optional ``pole_periodic_terms``. For the Jacobson (2009)
    parameterisation use ``jacobson_converted_iau_rotation_model`` instead.
    """
    rm = settings.rotation_model

    nominal_pole = np.deg2rad(np.asarray(rm.nominal_pole, dtype=float))
    pole_periodic_terms = _parse_pole_periodic_terms(getattr(rm, "pole_periodic_terms", None))

    _apply_iau_rotation_model(
        body_name, rm, body_settings, original_frame, nominal_pole, pole_periodic_terms
    )


def _configure_jacobson_converted_iau_rotation_model(
    body_name: str,
    settings: DictConfig,
    body_settings: env_setup.BodyListSettings,
    original_frame: str,
) -> None:
    """Configure an IAU-style rotation model from Jacobson (2009) parameters.

    The pole and nutation terms are derived from the raw Jacobson (2009)
    parameters (``pole_ra``, ``pole_dec``, ``pole_epsilon``, ``pole_omega_0``,
    ``pole_omega_dot``, ``pole_epoch``) and then fed into the same IAU rotation
    model as ``iau_rotation_model``. Units follow the paper: angles in degrees,
    ``pole_omega_dot`` in degrees per century.
    """
    rm = settings.rotation_model

    nominal_pole, pole_periodic_terms = _derive_jacobson_pole(rm)

    _apply_iau_rotation_model(
        body_name, rm, body_settings, original_frame, nominal_pole, pole_periodic_terms
    )


def _apply_iau_rotation_model(
    body_name: str,
    rm: DictConfig,
    body_settings: env_setup.BodyListSettings,
    original_frame: str,
    nominal_pole: np.ndarray,
    pole_periodic_terms: dict[float, tuple[np.ndarray, float]],
) -> None:
    """Build and assign the IAU rotation model settings from resolved inputs.

    Shared by ``iau_rotation_model`` and ``jacobson_converted_iau_rotation_model``.
    """
    target_frame = getattr(rm, "target_frame", f"IAU_{body_name.capitalize()}")
    angle_base_frame = getattr(rm, "angle_base_frame", "J2000")

    nominal_meridian = np.deg2rad(rm.nominal_meridian)
    rotation_rate = np.deg2rad(rm.rotation_rate) / constants.JULIAN_DAY
    pole_precession = (
        np.deg2rad(np.asarray(getattr(rm, "pole_precession", [0.0, 0.0]), dtype=float))
        / constants.JULIAN_DAY
    )

    meridian_periodic_terms = _parse_meridian_periodic_terms(
        getattr(rm, "meridian_periodic_terms", None)
    )

    logger.info(
        f"Configuring IAU rotation model for {body_name} "
        f"(target frame '{target_frame}', angle base frame '{angle_base_frame}', "
        f"{len(meridian_periodic_terms)} meridian and "
        f"{len(pole_periodic_terms)} pole periodic term(s))."
    )

    body_settings.get(
        body_name
    ).rotation_model_settings = env_setup.rotation_model.iau_rotation_model(
        original_frame,
        target_frame,
        nominal_meridian,
        nominal_pole,
        rotation_rate,
        pole_precession,
        meridian_periodic_terms,
        pole_periodic_terms,
        angle_base_frame=angle_base_frame,
    )


def _derive_jacobson_pole(
    rm: DictConfig,
) -> tuple[np.ndarray, dict[float, tuple[np.ndarray, float]]]:
    """Derive the IAU pole and nutation terms from Jacobson (2009) parameters.

    Jacobson (2009) parameterises Neptune's pole as

        alpha(t) = alpha_r + alpha_1 sin(omega t) + alpha_2 sin(2 omega t)
        delta(t) = delta_r + delta_1 cos(omega t) + delta_2 cos(2 omega t)
        omega(t) = omega_0 + omega_dot (t - t_0)

    where the amplitudes follow from the pole offset ``epsilon``. The paper
    values (degrees, degrees/century) are converted here into the
    ``nominal_pole`` and ``pole_periodic_terms`` inputs expected by tudatpy.
    """
    alpha_r = np.deg2rad(rm.pole_ra)
    delta_r = np.deg2rad(rm.pole_dec)
    epsilon = np.deg2rad(rm.pole_epsilon)
    omega_0 = np.deg2rad(rm.pole_omega_0)
    omega_dot = np.deg2rad(rm.pole_omega_dot) / _JULIAN_CENTURY

    # Shift omega_0 from the paper epoch to J2000.
    epoch = np.datetime64(rm.pole_epoch)
    j2000 = np.datetime64("2000-01-01T12:00:00")
    seconds_to_j2000 = (j2000 - epoch) / np.timedelta64(1, "s")
    omega_0 = omega_0 + omega_dot * seconds_to_j2000

    alpha_0 = alpha_r
    alpha_1 = epsilon / np.cos(delta_r)
    alpha_2 = -0.5 * epsilon**2 * np.tan(delta_r) / np.cos(delta_r)

    delta_0 = delta_r - 0.25 * epsilon**2 * np.tan(delta_r)
    delta_1 = -epsilon
    delta_2 = 0.25 * epsilon**2 * np.tan(delta_r)

    nominal_pole = np.array([alpha_0, delta_0])
    pole_periodic_terms = {
        omega_dot: (np.array([alpha_1, delta_1]), omega_0),
        2.0 * omega_dot: (np.array([alpha_2, delta_2]), 2.0 * omega_0),
    }
    return nominal_pole, pole_periodic_terms


def _parse_meridian_periodic_terms(
    terms: list[DictConfig] | None,
) -> dict[float, tuple[float, float]]:
    """Parse meridian (W) libration terms into the mapping expected by tudatpy.

    Each entry must provide ``frequency`` (deg/century), ``amplitude`` (deg) and
    ``phase`` (deg). The returned mapping is keyed by the angular frequency in
    rad/s, with values ``(W_i, phi_W_i)`` in radians.
    """
    if not terms:
        return {}

    parsed: dict[float, tuple[float, float]] = {}
    for term in terms:
        omega = np.deg2rad(term.frequency) / _JULIAN_CENTURY
        parsed[omega] = (np.deg2rad(term.amplitude), np.deg2rad(term.phase))
    return parsed


def _parse_pole_periodic_terms(
    terms: list[DictConfig] | None,
) -> dict[float, tuple[np.ndarray, float]]:
    """Parse pole (alpha, delta) nutation terms into the mapping expected by tudatpy.

    Each entry must provide ``frequency`` (deg/century), ``amplitude``
    (``[alpha_i, delta_i]`` in deg) and ``phase`` (deg). The returned mapping is
    keyed by the angular frequency in rad/s, with values
    ``([alpha_i, delta_i], phi_N_i)`` in radians.
    """
    if not terms:
        return {}

    parsed: dict[float, tuple[np.ndarray, float]] = {}
    for term in terms:
        omega = np.deg2rad(term.frequency) / _JULIAN_CENTURY
        amplitude = np.deg2rad(np.asarray(term.amplitude, dtype=float))
        parsed[omega] = (amplitude, np.deg2rad(term.phase))
    return parsed


def _configure_shape_model(
    body_name: str, settings: DictConfig, body_settings: env_setup.BodyListSettings
) -> None:
    """Configure shape model for a body."""
    if "shape_model" not in settings:
        return

    shape_model_type = settings.shape_model.type
    logger.info(f"Setting shape model for {body_name}: {shape_model_type}")

    match shape_model_type:
        case "oblate_spherical_spice":
            logger.info(f"Configuring oblate spherical shape model from SPICE for {body_name}.")
            body_settings.get(body_name).shape_settings = env_setup.shape.oblate_spherical_spice()
        case _:
            raise ValueError(f"Unsupported shape model for {body_name}: {shape_model_type}")


def _setup_frame_origin_ephemeris(
    cfg: DictConfig, body_settings: env_setup.BodyListSettings
) -> None:
    """Setup ephemeris for the global frame origin if needed."""
    if cfg.global_frame_origin == "SSB" or cfg.global_frame_origin not in cfg.bodies_to_create:
        return

    origin_settings = body_settings.get(cfg.global_frame_origin)
    if getattr(origin_settings, "ephemeris_settings", None) is not None:
        logger.debug(f"Ephemeris already configured for frame origin {cfg.global_frame_origin}.")
        return

    logger.info(
        f"Setting ephemeris for global frame origin {cfg.global_frame_origin} "
        f"using direct SPICE from SSB."
    )
    origin_settings.ephemeris_settings = env_setup.ephemeris.direct_spice(
        "SSB",
        cfg.global_frame_orientation,
        cfg.global_frame_origin,
    )


def _setup_neptune_default_ephemeris(
    cfg: DictConfig, body_settings: env_setup.BodyListSettings
) -> None:
    """Setup default ephemeris for Neptune if not already configured."""
    if "Neptune" not in cfg.bodies_to_create:
        return

    neptune_settings = body_settings.get("Neptune")
    if getattr(neptune_settings, "ephemeris_settings", None) is not None:
        logger.debug("Neptune ephemeris already configured.")
        return

    logger.info(
        f"Setting default ephemeris for Neptune using direct SPICE "
        f"(relative to {cfg.global_frame_origin})."
    )
    neptune_settings.ephemeris_settings = env_setup.ephemeris.direct_spice(
        cfg.global_frame_origin, cfg.global_frame_orientation
    )


def compute_normalized_coefficients(J2: float, J4: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized spherical harmonic coefficients from J2 and J4."""
    Cbar = np.zeros((5, 5))
    Sbar = np.zeros_like(Cbar)

    # Normalized coefficients following
    # Eckman, R.A., Brown, A.J., & Adamo, D.R. (2011).
    # Normalization of Gravitational Acceleration Models.
    Cbar[0, 0] = 1.0  # C̄₀₀ = 1 represents central point-mass gravity
    Cbar[2, 0] = -J2 / np.sqrt(5.0)  # C̄20 = -J2 / sqrt(2*2+1)
    Cbar[4, 0] = -J4 / 3.0  # C̄40 = -J4 / sqrt(2*4+1) = -J4/3

    return Cbar, Sbar


def _setup_gravity_neptune_jacobson2009(
    cfg: DictConfig, body_settings: env_setup.BodyListSettings
) -> None:
    """Setup Neptune's Jacobson 2009 gravity field model."""
    logger.warning(
        """_setup_gravity_neptune_jacobson2009 is deprecated and will be removed """
        """in future versions. Use updated configuration methods instead."""
    )
    # copied from Atanas Dzhurkov (2026)
    # Define spherical harmonics from Jacobson 2009
    J2 = 3408.428530717952e-6
    J4 = -33.398917590066e-6
    C20 = -J2 / np.sqrt(5.0)  # C̄20 = -J2 / sqrt(2*2+1)
    C40 = -J4 / 3.0  # C̄40 = -J4 / sqrt(2*4+1) = -J4/3

    # Build coefficient matrices (normalized)
    l_max = 4
    Cbar = np.zeros((l_max + 1, l_max + 1))
    Sbar = np.zeros_like(Cbar)
    Cbar[0, 0] = 1.0  # C̄₀₀ = 1 represents central point-mass gravity
    Cbar[2, 0] = C20
    Cbar[4, 0] = C40

    # Get GM and radius from SPICE
    mu_N = 6836527.100580397 - 1427.598140725034 # km^3/s^2 (Neptune GM minus Triton GM)
    mu_N = mu_N * 1e9 # Scale to SI units (m^3/s^2)
    radii_km =  [25_225.0, 25_225.0, 25_225.0] # km (Neptune equatorial radius from Jacobson 2009)
    R_eq = radii_km[0] * 1e3  # meters (use equatorial as reference radius)

    body_settings.get(
        "Neptune"
    ).gravity_field_settings = env_setup.gravity_field.spherical_harmonic(
        gravitational_parameter=mu_N,
        reference_radius=R_eq,
        normalized_cosine_coefficients=Cbar,
        normalized_sine_coefficients=Sbar,
        associated_reference_frame="IAU_Neptune",
    )


def _setup_rotation_neptune_iau2015(
    cfg: DictConfig,
    body_settings: env_setup.BodyListSettings,
    original_frame: str,
) -> None:
    """Setup Neptune's IAU2015 rotation model."""
    logger.warning(
        """This function is deprecated and will be removed in future versions. """
        """Use updated configuration methods instead."""
    )
    target_frame = "IAU_Neptune"
    # Copied from Atanas Dzhurkov (2026), adapted to fit Hydra configuration
    nominal_meridian = np.deg2rad(249.978)  # W_0
    nominal_pole = np.deg2rad(np.array([299.36, 43.46]))  # alpha_0 and delta_0
    rotation_rate = np.deg2rad(
        541.1397757 / 24 / 3600
    )  # W_0_dot (in paper it's multipled by day so /24/3600 should align with tudat check!)
    pole_precession = np.array([0, 0])  # alpha_0_dot and delta_0_dot are 0
    merdian_periodic_terms = {
        np.deg2rad(52.316 / 36525 / 24 / 3600): (
            np.deg2rad(-0.48),
            np.deg2rad(357.85),
        )
    }  # w_N_i, W_i, Phi_N_i in that order

    # Values for alpha and delta from IAU 2015
    w_n_i = np.deg2rad(52.316 / 36525 / 24 / 3600)
    alpha_i = np.deg2rad(0.7)
    delta_i = np.deg2rad(-0.51)
    phi = np.deg2rad(357.85)

    # Create the numpy array for [alpha_i, delta_i] as a 2x1 column vector
    alpha_delta = np.array([alpha_i, delta_i])

    if "initial_Pole_Pos" in cfg.bodies_to_create["Neptune"]:
        nominal_pole = cfg.bodies_to_create["Neptune"]["initial_Pole_Pos"]
    if "initial_Pole_lib_deg1" in cfg.bodies_to_create["Neptune"]:
        alpha_delta = cfg.bodies_to_create["Neptune"]["initial_Pole_lib_deg1"]

    # Create the dictionary
    data = {w_n_i: (alpha_delta, phi)}
    pole_periodic_terms = data

    body_settings.get(
        "Neptune"
    ).rotation_model_settings = env_setup.rotation_model.iau_rotation_model(
        original_frame,
        target_frame,
        nominal_meridian,
        nominal_pole,
        rotation_rate,
        pole_precession,
        merdian_periodic_terms,
        pole_periodic_terms,
        angle_base_frame="J2000",
    )


def _setup_rotation_neptune_jacobson2009(
    cfg: DictConfig,
    body_settings: env_setup.BodyListSettings,
    original_frame: str,
) -> None:
    """Setup Neptune's Jacobson 2009 pole rotation model."""
    logger.warning(
        """This function is deprecated and will be removed in future versions. """
        """Use updated configuration methods instead."""
    )
    target_frame = "IAU_Neptune"
    # Copied from Atanas Dzhurkov (2026), adapted to fit Hydra
    alpha_r = np.deg2rad(
        299.4608612607558
    )  # as defined by Jacbson 2009 (check paper for uncertanties)
    delta_r = np.deg2rad(
        43.4048107907141
    )  # as defined by Jacbson 2009 (check paper for uncertanties)
    epsilon = np.deg2rad(0.4616274249865)
    omega_0 = np.deg2rad(352.1753923868973)  # 1989 August 25 needs to be adjusted to J2000
    omega_dot = np.deg2rad(52.3836218446110 / 36525 / 24 / 3600)  # rad/sec

    t0 = np.datetime64("1989-08-25T00:00:00")
    t1 = np.datetime64("2000-01-01T12:00:00")
    seconds_to_J2000 = (t1 - t0) / np.timedelta64(1, "s")
    omega_0 = omega_0 + omega_dot * seconds_to_J2000  # adjusted for J2000 !!

    alpha_0 = alpha_r
    alpha_1 = epsilon * (1 / np.cos(delta_r))
    alpha_2 = -1 / 2 * epsilon**2 * np.tan(delta_r) / np.cos(delta_r)

    delta_0 = delta_r - 1 / 4 * epsilon**2 * np.tan(delta_r)
    delta_1 = -epsilon
    delta_2 = 1 / 4 * epsilon**2 * np.tan(delta_r)

    alpha_delta_1 = np.array([alpha_1, delta_1])
    alpha_delta_2 = np.array([alpha_2, delta_2])

    # Order in a way Tudat accepts
    nominal_meridian = np.deg2rad(249.978)  # W_0 from IAU (not relevant for this study)
    nominal_pole = np.array([alpha_0, delta_0])  # alpha_0 and delta_0
    rotation_rate = np.deg2rad(
        541.1397757 / 24 / 3600
    )  # W_0_dot from IAU (not relevant for this study)
    pole_precession = np.array([0, 0])  # alpha_0_dot and delta_0_dot are 0
    merdian_periodic_terms = {
        np.deg2rad(52.316 / 36525 / 24 / 3600): (
            np.deg2rad(-0.48),
            np.deg2rad(357.85),
        )
    }  # w_N_i, W_i, Phi_N_i in that order from IAU (not relevant)

    data = {
        omega_dot: (alpha_delta_1, omega_0),
        2 * omega_dot: (alpha_delta_2, 2 * omega_0),
    }
    pole_periodic_terms = data

    # Assuming Jacboson 2009 is in J2000 frame and not ECLIPJ2000
    body_settings.get(
        "Neptune"
    ).rotation_model_settings = env_setup.rotation_model.iau_rotation_model(
        original_frame,
        target_frame,
        nominal_meridian,
        nominal_pole,
        rotation_rate,
        pole_precession,
        merdian_periodic_terms,
        pole_periodic_terms,
        angle_base_frame="J2000",
    )
