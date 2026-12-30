"""Pipeline stage: propagate an estimation's covariance over the fitted arc.

This stage does the expensive work and nothing else.  It reads the
:class:`~tudatpy.estimation.estimation_analysis.EstimationOutput` a solved fit
wrote, propagates its covariance matrix over a configured time grid, and saves
the result as a NumPy archive.  It draws no figures, so a change to a figure
title never re-runs it.

The propagation runs in a *fresh runtime*: the state transition and sensitivity
matrix interface is rebuilt from the variational results the estimation output
carries, so the :class:`~tudatpy.estimation.estimation_analysis.Estimator` that
produced the fit does not have to be alive.  That payload is only stored for
single-arc runs performed with ``save_state_history_per_iteration=True``, which
is what ``scripts/solve_estimation.py`` always sets.

Runnable in three ways:

* standalone, with the default config::

      python scripts/propagate_covariance.py

* standalone, against a different config::

      python scripts/propagate_covariance.py --config-name=propagate_covariance

* as a Snakemake rule, which additionally pins the input and output paths::

      python scripts/propagate_covariance.py \\
          estimation_output=<fit>/estimation_output.tudat \\
          hydra.run.dir=results/<stage>

Artifact written into the Hydra run directory:

``propagated_formal_errors.npz``
    The propagated covariance, reduced to what the figures need.  Keys:

    ``epochs``
        Seconds since J2000, one per grid point.
    ``formal_errors``
        ``(n, 6)`` Cartesian 1-sigma formal errors, in metres and metres/second.
    ``formal_errors_rsw``
        ``(n, 6)`` the same errors rotated into the RSW frame.
    ``rsw_components``
        ``(n, 3)`` the fitted trajectory minus the reference ephemeris, in RSW.
    ``rsw_sigma``
        ``(n, 3)`` the position formal errors in RSW, for the uncertainty
        envelopes.

    The RSW rotation uses the *fitted* state at each epoch, which is the same
    convention :class:`~orbitdet.visualization.RSWDistance` uses, so the
    components and the sigmas describe the same frame.

    ``output_file`` overrides the archive's name and location, relative to the
    Hydra run directory.  A stage that runs several fits side by side (the
    weighting-sensitivity study) points it at the fit's own folder, so each
    archive sits next to the fit it describes while the run directory stays
    free for the stage's own metadata.

A diverged fit has no covariance to propagate: the stage logs the reason and
writes no archive, and the rule ``touch()``es the declared output instead.  The
figures that read the archive drop the missing ones, so a diverged fit is
skipped rather than failing the chapter.

The stage is self-contained: it furnishes SPICE itself, because kernel state is
process-local and cannot be handed to another process.
"""

import logging
import os
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from tudatpy.astro import frame_conversion
from tudatpy.astro.time_representation import iso_string_to_epoch_time_object
from tudatpy.estimation import estimation_analysis as est_an

from orbitdet.estimation import read_divergence_report
from orbitdet.reproducibility import RuntimeContext, enforce_initialization, initialize
from orbitdet.utility import load_tudat_object

logger = logging.getLogger(__name__)


def _archive_path(cfg: DictConfig, output_dir: str) -> str:
    """Return the path the ``.npz`` archive is written to.

    ``output_file`` names the archive relative to the Hydra run directory, so a
    rule can keep the run directory for the stage's own metadata and put the
    archive next to the fit it describes.  Without it the archive keeps its
    historical name in the run directory.
    """
    name = cfg.get("output_file")
    if name is None:
        return os.path.join(output_dir, "propagated_formal_errors.npz")
    # ``normpath`` so a rule that points the archive at the fit's own folder
    # (``../propagated_formal_errors.npz`` from a stage subfolder) writes the
    # path the rule declared, not one that only resolves to it.
    return os.path.normpath(os.path.join(output_dir, str(name)))


def _output_times(cfg: DictConfig) -> np.ndarray:
    """Return the epochs the covariance is reported at, in seconds since J2000.

    The grid is built from ``start_date`` / ``end_date`` and ``step_days``, so a
    config describes the arc it wants rather than a list of numbers.  The
    endpoints are included: a figure that spans the fitted arc should reach both
    ends of it.
    """
    start = iso_string_to_epoch_time_object(cfg.start_date).to_float()
    end = iso_string_to_epoch_time_object(cfg.end_date).to_float()
    step_days = float(cfg.get("step_days", 10.0))
    if step_days <= 0:
        raise ValueError(f"step_days must be positive, got {step_days}.")

    step_seconds = step_days * 86400.0
    # ``arange`` excludes the end, so the last point is appended explicitly when
    # the grid does not land on it.  Without this the figure stops short of
    # ``end_date`` by up to one step.
    times = np.arange(start, end, step_seconds)
    if times.size == 0 or times[-1] < end:
        times = np.append(times, end)
    return times


def _fitted_states(result, epochs: np.ndarray) -> np.ndarray:
    """Interpolate the fitted trajectory onto the covariance epochs.

    The covariance is reported on a regular grid while the trajectory is stored
    at the integrator's own steps, so the two have to be brought onto a common
    grid before the RSW frame can be defined.  Linear interpolation is enough:
    the grid is coarse relative to the integrator step, and the RSW frame only
    needs the direction of the position vector.
    """
    history = result.state_history
    if not history:
        raise ValueError(
            "The final-iteration result carries no state history, so the RSW "
            "frame cannot be defined.  It was probably written with "
            "processing_settings.clear_numerical_solution enabled."
        )

    stored_epochs = np.array(list(history.keys()), dtype=float)
    stored_states = np.array(list(history.values()), dtype=float)
    order = np.argsort(stored_epochs)
    stored_epochs = stored_epochs[order]
    stored_states = stored_states[order]

    return np.column_stack(
        [np.interp(epochs, stored_epochs, stored_states[:, i]) for i in range(6)]
    )


def _rsw_formal_errors(covariances: dict, epochs: np.ndarray, states: np.ndarray) -> np.ndarray:
    """Rotate each propagated covariance into the RSW frame and take its diagonal.

    The rotation is block-diagonal over position and velocity, matching
    :func:`orbitdet.visualization.covariance_ellipses._rotate_covariance_to_rsw`,
    so the errors here describe the same frame the covariance figures use.
    """
    errors = np.zeros((len(epochs), 6))
    for index, epoch in enumerate(epochs):
        rotation = frame_conversion.inertial_to_rsw_rotation_matrix(states[index])
        full_rotation = np.block([[rotation, np.zeros((3, 3))], [np.zeros((3, 3)), rotation]])
        covariance_rsw = full_rotation @ np.asarray(covariances[epoch]) @ full_rotation.T
        errors[index] = np.sqrt(np.clip(np.diag(covariance_rsw), 0.0, None))
    return errors


def _rsw_components(result, epochs: np.ndarray, states: np.ndarray, cfg: DictConfig) -> np.ndarray:
    """Return the fitted trajectory minus the reference ephemeris, in RSW.

    The difference is read from the result's dependent-variable history rather
    than recomputed from the environment: the fit already saved
    ``relative_position(reference_body, fitted_body)``, so reading it back is
    both cheaper and exact.  ``dependent_variable_index`` selects it from the
    order the estimation config declared.

    The rotation uses the *fitted* state at each epoch, which is the same
    convention :class:`~orbitdet.visualization.RSWDistance` uses, so the
    components and the sigmas describe the same frame.
    """
    index = int(cfg.get("dependent_variable_index", 2))
    history = result.dependent_variable_history
    if not history:
        raise ValueError(
            "The final-iteration result carries no dependent-variable history, so "
            "the RSW difference cannot be read.  Declare the relative position in "
            "the estimation config's ``dependent_variables``."
        )

    stored_epochs = np.array(list(history.keys()), dtype=float)
    stored_values = np.array(list(history.values()), dtype=float)
    order = np.argsort(stored_epochs)
    stored_epochs = stored_epochs[order]
    stored_values = stored_values[order]

    # Each dependent variable contributes a block whose offset and width are the
    # keys of ``ordered_dependent_variable_settings``.  The widths are *not*
    # uniform: a ``keplerian_state`` is six wide while a ``relative_position`` is
    # three, so the offset cannot be derived from the index alone.  Assuming a
    # uniform width read Triton's orbital radius (~3.5e8 m) instead of the
    # relative position (~1e4 m) whenever a keplerian state preceded it.
    settings = result.ordered_dependent_variable_settings
    blocks = list(settings.keys())
    if not 0 <= index < len(blocks):
        raise ValueError(
            f"dependent_variable_index={index} is out of range: the result saved "
            f"{len(blocks)} variable(s)."
        )
    start, block_width = blocks[index]
    if start + block_width > stored_values.shape[1]:
        raise ValueError(
            f"dependent_variable_index={index} spans columns {start}.."
            f"{start + block_width}, but the history is only "
            f"{stored_values.shape[1]} wide."
        )
    if block_width < 3:
        raise ValueError(
            f"dependent_variable_index={index} is {block_width} wide, but a "
            "relative position needs three components."
        )

    relative_position = np.column_stack(
        [np.interp(epochs, stored_epochs, stored_values[:, start + axis]) for axis in range(3)]
    )

    components = np.zeros((len(epochs), 3))
    for epoch_index in range(len(epochs)):
        rotation = frame_conversion.inertial_to_rsw_rotation_matrix(states[epoch_index])
        components[epoch_index] = rotation @ relative_position[epoch_index]
    return components


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="propagate_covariance",
)
@enforce_initialization
def main(cfg: DictConfig):
    output_dir = HydraConfig.get().runtime.output_dir

    ctx: RuntimeContext = initialize(cfg)
    ctx.start_epoch = iso_string_to_epoch_time_object(cfg.start_date)
    ctx.end_epoch = iso_string_to_epoch_time_object(cfg.end_date)
    ctx.initial_epoch = iso_string_to_epoch_time_object(cfg.initial_epoch)

    # A diverged fit leaves no estimation output, only a sidecar saying so.  The
    # rule still declares an archive, so the stage logs the reason and returns;
    # the rule ``touch()``es the declared output and the figures that read the
    # archive drop it.
    report = read_divergence_report(Path(str(cfg.estimation_output)).parent)
    if report is not None:
        logger.warning(
            "The fit at %s diverged, so there is no covariance to propagate: %s",
            Path(str(cfg.estimation_output)).parent,
            report.get("reason", report.get("exception", "no detail recorded")),
        )
        return

    logger.info("Loading estimation output from %s", cfg.estimation_output)
    estimation_output = load_tudat_object(est_an.EstimationOutput, cfg.estimation_output)

    if not estimation_output.has_covariance_propagation_data:
        raise ValueError(
            f"The estimation output at {cfg.estimation_output} carries no "
            "covariance-propagation payload.  It is only stored for single-arc "
            "runs performed with save_state_history_per_iteration=True; "
            "scripts/solve_estimation.py always sets it, so an output without it "
            "was produced by a different stage."
        )

    epochs = _output_times(cfg)
    logger.info(
        "Propagating the covariance over %d epoch(s) from %s to %s ...",
        len(epochs),
        cfg.start_date,
        cfg.end_date,
    )
    covariances = est_an.propagate_covariance_from_estimation_output(estimation_output, epochs)
    logger.info("Covariance propagated to %d epoch(s).", len(covariances))

    formal_errors = np.array(
        [np.sqrt(np.clip(np.diag(np.asarray(covariances[epoch])), 0.0, None)) for epoch in epochs]
    )

    # The RSW frame needs the fitted trajectory, and the difference needs the
    # dependent-variable history the fit saved.  Both come from the result, so no
    # environment is built here: the covariance propagation runs entirely from
    # the estimation output's own payload.
    logger.info("Loading the final-iteration trajectory from %s", cfg.simulation_result)
    from tudatpy.dynamics import propagation as prop

    try:
        result = load_tudat_object(prop.SingleArcSimulationResults, cfg.simulation_result)
    except RuntimeError:
        variational = load_tudat_object(
            prop.SingleArcVariationalSimulationResults, cfg.simulation_result
        )
        result = variational.dynamics_results

    states = _fitted_states(result, epochs)
    formal_errors_rsw = _rsw_formal_errors(covariances, epochs, states)
    rsw_components = _rsw_components(result, epochs, states, cfg)
    rsw_sigma = formal_errors_rsw[:, :3]

    # -- Artifact ------------------------------------------------------
    archive_path = _archive_path(cfg, output_dir)
    Path(archive_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        archive_path,
        epochs=epochs,
        formal_errors=formal_errors,
        formal_errors_rsw=formal_errors_rsw,
        rsw_components=rsw_components,
        rsw_sigma=rsw_sigma,
    )
    logger.info("Propagated formal errors saved to %s", archive_path)
    logger.info("propagate_covariance stage completed.")


if __name__ == "__main__":
    main()
