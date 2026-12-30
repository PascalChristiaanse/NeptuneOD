"""Pipeline stage: solve the parameter estimation problem.

This stage does one thing: it solves the least-squares estimator problem for the
estimatable parameters named by the config and saves the resulting
:class:`~tudatpy.estimation.estimation_analysis.EstimationOutput`.  It propagates
no post-fit trajectory and draws no figures, so a change to a figure title or a
post-fit diagnostic never re-runs it.

Outlier rejection and weighting are applied here, before the estimator runs,
whenever the config enables them.  Both engines need the residuals, so the
pre-fit residuals are computed first, against the a priori ephemeris.  A config
that enables neither gets the collection back untouched.

The observations it consumes are the artifacts of the collection stage, not the
dataset config: ``observations`` and ``standard_frame`` name the
``observations.tudat`` / ``standard_frame.parquet`` pair written by
``scripts/generate_observation_collection.py`` (and carried through by
``scripts/prefit_residuals.py``).  The observation *models* are not serialized
with the collection, so they are rebuilt from it - which is what keeps this
stage independent of the collection config.

Runnable in three ways:

* standalone, with the default config::

      python scripts/solve_estimation.py

* standalone, against a different config::

      python scripts/solve_estimation.py \\
          --config-name=initial_state_estimation/estimation_pole_models

* as a Snakemake rule, which additionally pins the input and output paths::

      python scripts/solve_estimation.py \\
          observations=<collection>/observations.tudat \\
          standard_frame=<collection>/standard_frame.parquet \\
          hydra.run.dir=results/<stage>

Artifacts written into the Hydra run directory:

``estimation_output.tudat``
    The :class:`~tudatpy.estimation.estimation_analysis.EstimationOutput`,
    carrying the estimated parameters, the covariance, the residual history and
    the per-iteration parameter history.  Every post-fit stage and every
    estimation figure consumes this.
``estimation_log.log``
    The estimator's own iteration-by-iteration output, captured verbatim.  It is
    the solver's log, not this stage's - this stage's logging goes to the
    console.
``estimation_diverged.json``
    Written *instead of* the two artifacts above when the estimator raises.  A
    fit whose parameters are not separately observable diverges: the normal
    matrix is singular, the Gauss-Newton step explodes, and propagating the
    resulting parameters produces a non-finite state, which TudatPy reports as
    an exception from inside the estimator.  That is a property of the problem,
    not a bug, so it is recorded as a result rather than failing the stage.  The
    sidecar carries the exception and the last iteration the solver reached; see
    :mod:`orbitdet.estimation.divergence`.

The stage is self-contained: it furnishes SPICE itself, because kernel state is
process-local and cannot be handed to another process.
"""

import json
import logging
import os
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tudatpy.astro.time_representation import DateTime, iso_string_to_epoch_time_object
from tudatpy.dynamics import propagation_setup as prop_setup
from tudatpy.estimation import estimation_analysis as est_an
from tudatpy.estimation import observations as obs
from tudatpy.estimation.observations_setup import observations_simulation_settings as obs_sim_setup
from tudatpy.util import redirect_std

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.weight_calibration import calibration_factor
from orbitdet.data import KernelManager
from orbitdet.estimation import (
    divergence_report_path,
    get_apriori_covariance_matrix,
    get_estimatable_parameters,
    is_divergence,
    write_divergence_report,
)
from orbitdet.observations import (
    OutlierEngine,
    WeightEngine,
    create_observation_collection,
    rebuild_observation_models,
)
from orbitdet.observations.helpers import add_observatory_to_SOB
from orbitdet.reproducibility import RuntimeContext, enforce_initialization, initialize
from orbitdet.simulation import (
    get_dynamical_model,
    get_environment,
    get_integrator_settings,
    get_propagator_settings,
)
from orbitdet.utility import load_tudat_object, save_tudat_object
from tudatpy import constants

logger = logging.getLogger(__name__)


#: The simulation window must extend at least this far beyond the observation
#: window on each side.  The propagated body's ephemeris is a high-order
#: Lagrange interpolation of the state history, and a polynomial of that order
#: diverges near the edges of its tabulation (Runge's phenomenon).  Observations
#: that reach the edge of the simulated arc therefore see an artefact rather
#: than the trajectory, so the arc is padded by a year on each side.
#:
#: 365 days rather than a Julian year: a calendar year between two 1 January
#: epochs is 365 or 366 days, so requiring 365.25 would reject a config that
#: pads by exactly one calendar year.
MIN_SIMULATION_MARGIN = 365.0 * constants.JULIAN_DAY


def _iso_string(epoch: float) -> str:
    """Render seconds since J2000 as an ISO-8601 calendar string."""
    return DateTime.from_epoch(epoch).to_iso_string(add_T=True)


def _check_observation_window(cfg: DictConfig, observations) -> None:
    """Fail if the observations reach the edge of the simulated arc.

    The propagated body's ephemeris is a Lagrange interpolation of the state
    history.  Near the ends of that tabulation the polynomial is ill-conditioned
    and diverges, so an observation at the very edge of the arc is compared
    against an artefact.  This guard makes that a loud failure instead of a fit
    that silently never converges.

    Parameters
    ----------
    cfg : DictConfig
        The resolved experiment configuration; ``start_date`` / ``end_date``
        define the simulated arc.
    observations : obs.ObservationCollection
        The collection the fit consumes.

    Raises
    ------
    ValueError
        If any observation falls outside the simulated arc, or within
        :data:`MIN_SIMULATION_MARGIN` of either end of it.
    """
    # ``concatenated_times`` yields plain floats (seconds since J2000) on some
    # TudatPy builds and ``Time`` objects on others, so accept both.
    observation_times = np.array(
        [
            t.to_float() if hasattr(t, "to_float") else float(t)
            for t in observations.concatenated_times
        ]
    )
    if observation_times.size == 0:
        raise ValueError("The observation collection is empty; nothing to fit.")

    simulation_start = iso_string_to_epoch_time_object(cfg.start_date).to_float()
    simulation_end = iso_string_to_epoch_time_object(cfg.end_date).to_float()

    first_observation = observation_times.min()
    last_observation = observation_times.max()

    if first_observation < simulation_start or last_observation > simulation_end:
        raise ValueError(
            "Observations fall outside the simulated arc, so the propagated "
            "ephemeris would be extrapolated.\n"
            f"  observations: {_iso_string(first_observation)} .. {_iso_string(last_observation)}\n"
            f"  simulation:   {_iso_string(simulation_start)} .. {_iso_string(simulation_end)}\n"
            "Widen start_date / end_date, or narrow the observation period."
        )

    if first_observation - simulation_start < MIN_SIMULATION_MARGIN:
        raise ValueError(
            "The simulated arc starts less than one year before the first "
            "observation.  The propagated ephemeris is a high-order Lagrange "
            "interpolation, which diverges near the edge of its tabulation, so "
            "observations this close to the start would see an artefact.\n"
            f"  first observation: {_iso_string(first_observation)}\n"
            f"  simulation start:  {_iso_string(simulation_start)}\n"
            f"  margin:            "
            f"{(first_observation - simulation_start) / constants.JULIAN_DAY:.1f} d "
            f"(need >= {MIN_SIMULATION_MARGIN / constants.JULIAN_DAY:.0f} d)"
        )

    if simulation_end - last_observation < MIN_SIMULATION_MARGIN:
        raise ValueError(
            "The simulated arc ends less than one year after the last "
            "observation.  The propagated ephemeris is a high-order Lagrange "
            "interpolation, which diverges near the edge of its tabulation, so "
            "observations this close to the end would see an artefact.\n"
            f"  last observation: {_iso_string(last_observation)}\n"
            f"  simulation end:   {_iso_string(simulation_end)}\n"
            f"  margin:           "
            f"{(simulation_end - last_observation) / constants.JULIAN_DAY:.1f} d "
            f"(need >= {MIN_SIMULATION_MARGIN / constants.JULIAN_DAY:.0f} d)"
        )

    logger.info(
        "Observation window is inside the simulated arc with at least %.0f d margin on both sides.",
        MIN_SIMULATION_MARGIN / constants.JULIAN_DAY,
    )


def _preprocess_observations(
    cfg: DictConfig,
    observations,
    bodies,
    output_dir: Path,
    standard_frame: pd.DataFrame | None,
):
    """Apply the configured outlier rejection and weighting to a collection.

    Both engines need the residuals: outlier rejection thresholds them and every
    weighting strategy derives its sigmas from them.  The residuals are therefore
    computed here, against the a priori ephemeris, before either engine runs.

    The stage is a no-op when neither ``outlier_rejection`` nor ``weighting`` is
    enabled, so a config that names neither behaves exactly as before.

    Parameters
    ----------
    cfg : DictConfig
        The resolved experiment configuration.
    observations : obs.ObservationCollection
        The collection to preprocess.  Not modified in place.
    bodies : env.SystemOfBodies
        The system of bodies, used to evaluate the observation models.
    output_dir : Path
        The Hydra run directory.  The per-observation weights and the rejection
        report are written here.
    standard_frame : pd.DataFrame | None
        The frame the collection was built from.  The engines read standard-frame
        columns (notably ``scan_angle``) through an
        :class:`~orbitdet.analysis.ObservationAccess`, so it must be the frame
        that built *this* collection.  May be ``None`` when no engine is enabled.

    Returns
    -------
    tuple[obs.ObservationCollection, ObservationAccess | None]
        The preprocessed collection, and the access layer built for it (``None``
        when no engine ran).
    """
    outlier_cfg = OmegaConf.select(cfg, "outlier_rejection")
    weighting_cfg = OmegaConf.select(cfg, "weighting")
    reject_enabled = outlier_cfg is not None and outlier_cfg.get("enabled", False)
    weight_enabled = weighting_cfg is not None and weighting_cfg.get("enabled", False)

    if not reject_enabled and not weight_enabled:
        logger.info("Outlier rejection and weighting are both disabled.")
        return observations, None

    if standard_frame is None:
        raise ValueError(
            "Outlier rejection and/or weighting is enabled, but the config names no "
            "standard_frame.  Both engines read standard-frame columns, so the frame "
            "the collection was built from must be passed alongside it."
        )

    logger.info("Computing pre-fit residuals for outlier rejection and weighting...")
    # The environment is rebuilt from the dynamics config, which knows nothing
    # about the observatories the collection was built with - those were added
    # while the collection was created.  A station missing from the environment
    # cannot be resolved when the observation models are rebuilt, so the names
    # are read back off the collection and added here.
    stations = list(observations.get_reference_points_in_link_ends())
    for station in stations:
        add_observatory_to_SOB(cfg, bodies, station)
    if stations:
        logger.info("Added %d ground station(s) from the collection.", len(stations))

    models = rebuild_observation_models(observations)
    simulators = obs_sim_setup.create_observation_simulators(models, bodies)
    obs.compute_residuals_and_dependent_variables(observations, simulators, bodies)

    # Save the collection *with* its pre-fit residuals, before rejection removes
    # any of them.  The rejected rows only carry residuals here: once a set is
    # filtered, ``ObservationAccess.refresh`` can no longer read a residual for
    # the rows it no longer holds, so the post-rejection collection has NaN
    # residuals exactly where the outlier figure needs them.
    residuals_path = save_tudat_object(
        observations, os.path.join(output_dir, "prefit_residuals_observations")
    )
    logger.info("Pre-fit residual collection saved to %s", residuals_path)

    access = ObservationAccess.build(observations, standard_frame)
    logger.info("Pre-fit residuals computed for %d observation(s).", len(access.frame))

    if reject_enabled:
        logger.info("Applying outlier rejection...")
        outlier_engine = OutlierEngine.from_config(outlier_cfg)
        observations, rejection_metadata = outlier_engine.apply(observations, bodies, access=access)
        logger.info(
            "Outlier rejection complete: %d accepted, %d rejected out of %d",
            rejection_metadata["n_accepted"],
            rejection_metadata["n_rejected"],
            rejection_metadata["n_total_observations"],
        )
        rejection_path = output_dir / "outlier_rejection_metadata.json"
        with open(rejection_path, "w") as handle:
            json.dump(rejection_metadata, handle, indent=2, default=str)
        logger.info("Outlier rejection metadata saved to %s", rejection_path)

    if weight_enabled:
        logger.info("Applying weighting...")
        weight_engine = WeightEngine.from_config(
            weighting_cfg, default_clustering=OmegaConf.select(cfg, "clustering")
        )
        observations, weights_df = weight_engine.apply(
            observations, bodies, output_dir=output_dir, access=access
        )
        logger.info("Weighting complete: %d observation(s) weighted.", len(weights_df))

    return observations, access


def _build_estimation_input(
    cfg: DictConfig,
    observations,
    parameter_set,
) -> est_an.EstimationInput:
    """Assemble the estimation input, with or without an a priori constraint.

    The a priori covariance is optional: ``get_apriori_covariance_matrix``
    returns ``None`` when the config constrains nothing, and in that case the
    estimator runs unconstrained and no ``inverse_apriori_covariance`` is set.
    Whether the a priori parameter deviations are applied is likewise a config
    choice, so it is read here rather than assumed.
    """
    convergence_settings = est_an.estimation_convergence_checker(
        maximum_iterations=cfg.estimation.max_iterations,
        number_of_iterations_without_improvement=cfg.estimation.get(
            "max_iterations_without_improvement", cfg.estimation.max_iterations
        ),
        # A fit whose residual has stopped moving is converged even though the
        # iteration limit has not been reached.  Without this the checker can
        # only stop on the iteration cap, so a plateaued fit is reported as
        # "maximum number of iterations reached" and read as not converged.
        minimum_residual_change=cfg.estimation.get("minimum_residual_change", 0.0),
    )

    inverse_apriori_covariance = get_apriori_covariance_matrix(cfg, parameter_set)
    apply_deviation = bool(cfg.estimation.get("apply_apriori_parameter_deviation", False))

    if inverse_apriori_covariance is None:
        estimation_input = est_an.EstimationInput(
            observations_and_times=observations,
            convergence_checker=convergence_settings,
        )
        logger.info("Estimation input created without an a priori covariance.")
    else:
        estimation_input = est_an.EstimationInput(
            observations_and_times=observations,
            inverse_apriori_covariance=inverse_apriori_covariance,
            convergence_checker=convergence_settings,
            apply_apriori_parameter_deviation=apply_deviation,
        )
        logger.info(
            "Estimation input created with an a priori covariance of shape %s "
            "(apply_apriori_parameter_deviation=%s).",
            inverse_apriori_covariance.shape,
            apply_deviation,
        )

    # The per-iteration parameter and residual histories are what the estimation
    # figures and the best-iteration selection read, so they are always saved.
    # The state history is not: it is large, and nothing downstream consumes it.
    estimation_input.define_estimation_settings(
        save_state_history_per_iteration=True,
        save_residuals_and_parameters_per_iteration=True,
    )
    return estimation_input


def _build_dependent_variables(cfg: DictConfig) -> list:
    """Build every dependent-variable save setting, preserving config order."""
    entries = cfg.get("dependent_variables") or []
    return [_build_dependent_variable(entry) for entry in entries]


def _build_dependent_variable(entry: DictConfig):
    """Build one dependent-variable save setting from a config entry.

    The config names the variable with a ``type`` key and the bodies it refers
    to with ``body`` / ``central_body`` / ``secondary_body``.  Keeping the
    mapping here means the config stays declarative and the script stays free of
    hard-coded body names.
    """
    dependent_variable = prop_setup.dependent_variable
    variable_type = entry.type

    match variable_type:
        case "keplerian_state":
            return dependent_variable.keplerian_state(entry.body, entry.central_body)
        case "modified_equinoctial_state":
            return dependent_variable.modified_equinoctial_state(entry.body, entry.central_body)
        case "relative_position":
            return dependent_variable.relative_position(entry.body, entry.secondary_body)
        case "relative_velocity":
            return dependent_variable.relative_velocity(entry.body, entry.secondary_body)
        case _:
            raise ValueError(
                f"Unknown dependent variable type '{variable_type}'. Known: "
                "keplerian_state, modified_equinoctial_state, relative_position, "
                "relative_velocity."
            )


def _load_collection(cfg: DictConfig, bodies, standard_frame_path: str | None):
    """Return the observation collection and the frame that describes it.

    A config that names ``rebuild_collection: true`` builds the collection from
    the dataset configs instead of loading the saved one.  That is what the Gaia
    component strategies need: they read the archive's random/systematic
    covariance blocks from a process-local cache that only the collection builder
    populates, so a collection loaded from disk would silently fall back to the
    residual-driven weighting.  The archive query itself is disk-cached, so
    rebuilding costs a re-read rather than a re-download.

    ``standard_frame_path`` is optional: a config that enables neither outlier
    rejection nor weighting (nor calibration) never reads the frame, so it does
    not have to name one.  The frame is only loaded when a path is given.

    Returns
    -------
    tuple[obs.ObservationCollection, pd.DataFrame | None]
        The collection and the standard frame it was built from, or ``None``
        when no frame path was configured.
    """
    if cfg.get("rebuild_collection", False):
        logger.info("Rebuilding the observation collection from its dataset configs.")
        observations, _, standard_frame = create_observation_collection(cfg, bodies)
        logger.info(
            "Observation collection rebuilt with %d observation(s) in %d set(s).",
            len(observations.concatenated_times),
            len(observations.get_single_observation_sets()),
        )
        return observations, standard_frame

    logger.info("Loading observation collection from %s", cfg.observations)
    observations = load_tudat_object(obs.ObservationCollection, cfg.observations)
    logger.info(
        "Observation collection loaded with %d observation(s) in %d set(s).",
        len(observations.concatenated_times),
        len(observations.get_single_observation_sets()),
    )
    if standard_frame_path is None:
        return observations, None
    return observations, pd.read_parquet(standard_frame_path)


def _fit(
    cfg: DictConfig,
    ctx: RuntimeContext,
    bodies,
    propagator_settings,
    observations,
    standard_frame: pd.DataFrame | None,
    output_dir: Path,
    *,
    sigma_scale: float = 1.0,
    sigma_scale_select: str | None = None,
):
    """Preprocess the collection and solve the estimation problem once.

    ``sigma_scale`` multiplies every sigma the weighting config resolves, which
    is how the calibration pass applies its factor: the config is re-resolved
    with the factor folded in, so the fit sees a genuinely rescaled weighting
    rather than a post-hoc correction.

    Returns
    -------
    tuple[est_an.EstimationOutput, obs.ObservationCollection] | None
        The estimation output and the filtered collection it was run against, or
        ``None`` when the fit diverged.
    """
    fit_cfg = cfg
    if sigma_scale != 1.0:
        fit_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        weighting = OmegaConf.select(fit_cfg, "weighting")
        if weighting is None:
            raise ValueError(
                "A calibration factor was requested, but the config enables no weighting."
            )
        weighting["sigma_scale"] = float(sigma_scale)
        if sigma_scale_select is not None:
            weighting["sigma_scale_select"] = sigma_scale_select
        logger.info(
            "Applying a global sigma scale of %.6f to %s.",
            sigma_scale,
            "every weighting scheme" if sigma_scale_select is None else sigma_scale_select,
        )

    observations, _ = _preprocess_observations(
        fit_cfg, observations, bodies, output_dir, standard_frame
    )

    # Save the preprocessed collection.  The estimator only ever sees the
    # accepted observations, so without this artifact the rejected rows exist
    # nowhere on disk: the collection stage's output is the *pre*-rejection
    # collection, and the estimation output carries no observation set.  The
    # outlier-rejection figure needs both halves, so it reads this file.
    filtered_path = save_tudat_object(
        observations, os.path.join(output_dir, "filtered_observations")
    )
    logger.info("Preprocessed observation collection saved to %s", filtered_path)

    # The collection carries the observable types, link ends and epochs, but not
    # the model settings - those are not serializable.  Rebuilding them from the
    # collection is what keeps this stage independent of the collection config.
    observation_models = rebuild_observation_models(observations)
    logger.info("Rebuilt %d observation model(s) from the collection.", len(observation_models))

    parameter_set = get_estimatable_parameters(cfg, ctx, propagator_settings, bodies)
    logger.info("Parameter set for estimation created successfully.")
    logger.info("Initial parameter vector: %s", parameter_set.parameter_vector)

    estimator = est_an.Estimator(
        bodies,
        parameter_set,
        observation_models,
        propagator_settings,
        False,
    )
    estimation_input = _build_estimation_input(cfg, observations, parameter_set)

    # -- Solve ---------------------------------------------------------
    estimation_log_path = output_dir / "estimation_log.log"
    logger.info("Starting estimation...")
    try:
        with redirect_std(str(estimation_log_path)):
            estimation_output = estimator.perform_estimation(estimation_input)
    except Exception as error:
        # A fit whose parameters are not separately observable diverges: the
        # normal matrix is singular, the Gauss-Newton step explodes, and the
        # resulting parameters cannot be propagated.  That is a property of the
        # problem, not a bug, so it is recorded as a result and the stage
        # succeeds.  The sidecar is what tells the analysis the fit diverged;
        # the artifacts are deliberately not written.
        #
        # Anything else - a missing kernel, a malformed observation model - is a
        # genuine error and is re-raised, so it still fails the stage loudly.
        log_text = (
            estimation_log_path.read_text(errors="replace") if estimation_log_path.is_file() else ""
        )
        if not is_divergence(error, log_text):
            raise

        logger.warning(
            "Estimation diverged (%s: %s). Recording the divergence in %s.",
            type(error).__name__,
            error,
            divergence_report_path(output_dir),
        )
        report_path = write_divergence_report(output_dir, error, log_text=log_text)
        logger.warning("Divergence recorded in %s; no estimation output written.", report_path)
        return None

    logger.info("Estimation completed. Solver output logged to %s", estimation_log_path)
    return estimation_output, observations


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="solve_estimation",
)
@enforce_initialization
def main(cfg: DictConfig):
    output_dir = Path(HydraConfig.get().runtime.output_dir)

    ctx: RuntimeContext = initialize(cfg)

    # Inject the epochs the propagator and the estimator need.
    ctx.start_epoch = iso_string_to_epoch_time_object(cfg.start_date)
    ctx.end_epoch = iso_string_to_epoch_time_object(cfg.end_date)
    ctx.initial_epoch = iso_string_to_epoch_time_object(cfg.initial_epoch)

    # Kernel state is process-local, so every stage furnishes SPICE itself.
    logger.info("Loading kernels...")
    km: KernelManager = KernelManager(cfg)
    km.download_all_kernels()
    km.furnish()
    km.download_all_data_files()
    logger.info("Kernels loaded and furnished successfully.")

    bodies = get_environment(cfg, ctx)
    accelerations = get_dynamical_model(cfg, ctx, bodies)
    integrator = get_integrator_settings(cfg, ctx)
    dependent_variables_to_save = _build_dependent_variables(cfg)
    propagator_settings = get_propagator_settings(
        cfg, ctx, accelerations, integrator, dependent_variables_to_save=dependent_variables_to_save
    )
    logger.info("Environment and propagator settings created successfully.")

    observations, standard_frame = _load_collection(
        cfg, bodies, cfg.get("standard_frame")
    )
    _check_observation_window(cfg, observations)

    result = _fit(
        cfg, ctx, bodies, propagator_settings, observations, standard_frame, output_dir
    )
    if result is None:
        logger.info("solve_estimation stage completed (fit diverged).")
        return
    estimation_output, filtered = result

    # -- Calibration ---------------------------------------------------
    # A scheme whose sigmas are off by a common factor s reports
    # chi2/nu ~ 1/s^2, so one refit with every sigma multiplied by sqrt(chi2/nu)
    # calibrates it.  One pass is enough: the refit's chi2/nu is ~1 by
    # construction, so a second would only chase the change the refit introduces.
    calibration = OmegaConf.select(cfg, "calibration")
    if calibration is not None and calibration.get("enabled", False):
        if standard_frame is None:
            raise ValueError(
                "Calibration is enabled, but the config names no standard_frame.  "
                "Calibration reads standard-frame columns, so the frame the "
                "collection was built from must be passed alongside it."
            )
        select = calibration.get("select")
        factor = calibration_factor(
            estimation_output, filtered, standard_frame, select=select
        )
        logger.info(
            "Calibration: chi2/nu = %.6f, global sigma factor = %.6f",
            factor**2,
            factor,
        )
        if not np.isfinite(factor) or factor <= 0.0:
            raise ValueError(
                f"Calibration produced a non-positive factor ({factor!r}); the fit's "
                "chi2/nu cannot be used to rescale the weighting."
            )
        result = _fit(
            cfg,
            ctx,
            bodies,
            propagator_settings,
            observations,
            standard_frame,
            output_dir,
            sigma_scale=factor,
            sigma_scale_select=select,
        )
        if result is None:
            logger.info("solve_estimation stage completed (calibrated fit diverged).")
            return
        estimation_output, filtered = result

        # Record the factor so the table and the figures can report it.
        calibration_path = output_dir / "calibration.json"
        with open(calibration_path, "w") as handle:
            json.dump(
                {
                    "sigma_scale": factor,
                    "chi2_over_nu_before": factor**2,
                    "select": select,
                },
                handle,
                indent=2,
            )
        logger.info("Calibration factor recorded in %s", calibration_path)

    # -- Artifact ------------------------------------------------------
    output_path = save_tudat_object(
        estimation_output, os.path.join(output_dir, "estimation_output")
    )
    logger.info("Estimation output saved to %s", output_path)
    logger.info("Final estimated parameters: %s", estimation_output.final_parameters)
    logger.info("Best iteration: %d", estimation_output.best_iteration)

    output_path = save_tudat_object(
        estimation_output.simulation_results_per_iteration[estimation_output.best_iteration],
        os.path.join(output_dir, "final_iteration_simulation_results"),
    )
    logger.info("Final iteration simulation results saved to %s", output_path)

    logger.info("solve_estimation stage completed.")


if __name__ == "__main__":
    main()
