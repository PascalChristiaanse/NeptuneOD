"""Pipeline stage: validate an integrator against a reference.

Two strategies are available, selected by ``validation.strategy``:

``richardson``
    Propagate the model twice, at the requested timestep and at half of it.
    The difference between the two state histories is an estimate of the local
    truncation error.  This is cheap and needs no reference, but it breaks down
    when the step aliases with a fast periodic term: the Δt and Δt/2 runs then
    disagree for reasons that are not truncation error, and the curve is not
    monotonic.

``benchmark``
    Propagate the model once at the requested timestep and once with a trusted
    reference combination (``validation.benchmark``).  The difference is the
    accumulated drift from that reference, which is the quantity the production
    fit actually cares about.  Use this for stiff models, where aliasing makes
    the Richardson estimate meaningless.

The stage does one thing: it produces the error series.  It draws no figures
and makes no pass/fail decision, so a change to a figure title or to the
tolerance never re-runs a propagation.

Runnable standalone, against the default config::

    python scripts/validate_integrator.py

or naming the model and timestep to validate::

    python scripts/validate_integrator.py \\
        --config-name dynamics_validation/validate_integrator \\
        hydra.run.dir=results/<stage>/<model>/<timestep> \\
        dynamics=<model> \\
        validation.timestep=<timestep>

Artifacts written into the Hydra run directory:

``validation_results.npz``
    The compared epochs, both state histories, their difference and the
    per-epoch position/velocity error norms.
``validation_metadata.json``
    The settings the run used and the summary statistics, so the analysis stage
    does not have to re-derive them from the arrays.
"""

import json
import logging
import time
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from tudatpy.astro.time_representation import DateTime, iso_string_to_epoch_time_object
from tudatpy.dynamics import simulator as sim

from orbitdet.data import KernelManager
from orbitdet.reproducibility import RuntimeContext, enforce_initialization, initialize
from orbitdet.simulation import (
    build_integrator_settings,
    get_dynamical_model,
    get_environment,
    get_propagator_settings,
)
from orbitdet.validation import (
    build_combination_settings,
    compare_outcomes,
    run_propagation,
)

logger = logging.getLogger(__name__)


def _propagate(cfg, ctx, bodies, accelerations, timestep: float, integrator_type: str):
    """Propagate the configured model at *timestep* and return its state history."""
    integrator = build_integrator_settings(timestep, integrator_type, cfg)
    propagator = get_propagator_settings(cfg, ctx, accelerations, integrator, [])
    started = time.perf_counter()
    simulator = sim.create_dynamics_simulator(bodies, propagator)
    elapsed = time.perf_counter() - started
    history = simulator.propagation_results.state_history
    logger.info(
        "Propagation at Δt = %.1f s done: %d epochs in %.2f s.",
        timestep,
        len(history),
        elapsed,
    )
    return history, elapsed


def _run_benchmark(cfg, ctx, bodies, accelerations, integrator_type: str, timestep: float):
    """Compare one combination against a trusted reference combination.

    Both propagations share the dynamical model and the initial state; only the
    integrator differs.  The difference is the drift the production fit would
    accumulate, which is meaningful even when the step aliases with a fast
    periodic term and the Richardson estimate is not.
    """
    benchmark = cfg.validation.benchmark
    ref_type = benchmark.integrator_type
    ref_timestep = float(benchmark.timestep)
    buffer = int(cfg.validation.get("buffer", 0))
    interpolator_order = int(cfg.validation.get("interpolator_order", 8))

    if (integrator_type, timestep) == (ref_type, ref_timestep):
        raise ValueError(
            "The test and benchmark combinations are identical; there is nothing to validate."
        )

    logger.info(
        "Benchmarking '%s' at Δt = %.1f s against '%s' at Δt = %.1f s.",
        integrator_type,
        timestep,
        ref_type,
        ref_timestep,
    )

    # Resolve the initial state once, from the reference, and hand it to both
    # propagators verbatim, so the comparison measures accumulated integration
    # error rather than an offset between two independently resolved states.
    reference_settings = build_combination_settings(
        cfg, ctx, accelerations, ref_type, ref_timestep, "cowell", initial_state=None
    )
    shared_initial_state = np.array(reference_settings.initial_states, dtype=float).flatten()

    test_settings = build_combination_settings(
        cfg,
        ctx,
        accelerations,
        integrator_type,
        timestep,
        "cowell",
        initial_state=shared_initial_state,
    )

    reference = run_propagation(
        bodies,
        reference_settings,
        label=f"{ref_type} @ {ref_timestep:.0f}s",
        integrator_type=ref_type,
        timestep=ref_timestep,
        propagator="cowell",
    )
    test = run_propagation(
        bodies,
        test_settings,
        label=f"{integrator_type} @ {timestep:.0f}s",
        integrator_type=integrator_type,
        timestep=timestep,
        propagator="cowell",
    )

    comparison = compare_outcomes(
        reference, test, buffer=buffer, interpolator_order=interpolator_order
    )

    epochs = comparison.epochs
    differences = np.hstack([comparison.pos_diff, comparison.vel_diff])
    pos_diff_norm = comparison.pos_diff_norm
    vel_diff_norm = comparison.vel_diff_norm

    pos_rms = float(np.sqrt(np.mean(pos_diff_norm**2)))
    vel_rms = float(np.sqrt(np.mean(vel_diff_norm**2)))
    logger.info(
        "Benchmark error: position RMS = %.6e m, velocity RMS = %.6e m/s.",
        pos_rms,
        vel_rms,
    )

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    npz_path = output_dir / "validation_results.npz"
    np.savez(
        npz_path,
        epochs=epochs,
        states_coarse=test.states[: len(epochs)],
        states_fine=reference.states[: len(epochs)],
        differences=differences,
        pos_diff_norm=pos_diff_norm,
        vel_diff_norm=vel_diff_norm,
        timestep=timestep,
        integrator_type=integrator_type,
        strategy="benchmark",
        integration_time=test.integration_time + reference.integration_time,
    )
    logger.info("Results saved to %s", npz_path)

    metadata = {
        "dynamics_model": cfg.get("dynamics_model"),
        "strategy": "benchmark",
        "integrator_type": integrator_type,
        "timestep": timestep,
        "benchmark_integrator_type": ref_type,
        "benchmark_timestep": ref_timestep,
        "start_date": cfg.start_date,
        "end_date": cfg.end_date,
        "initial_epoch": cfg.initial_epoch,
        "n_compared_epochs": len(epochs),
        "pos_diff_rms": pos_rms,
        "vel_diff_rms": vel_rms,
        "pos_diff_max": float(pos_diff_norm.max()),
        "integration_time": test.integration_time + reference.integration_time,
    }
    metadata_path = output_dir / "validation_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Metadata saved to %s", metadata_path)
    logger.info("Integrator validation complete.")


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="dynamics_validation/validate_integrator",
)
@enforce_initialization
def main(cfg: DictConfig):
    output_dir = Path(HydraConfig.get().runtime.output_dir)

    ctx: RuntimeContext = initialize(cfg)
    ctx.start_epoch = iso_string_to_epoch_time_object(cfg.start_date)
    ctx.end_epoch = iso_string_to_epoch_time_object(cfg.end_date)
    ctx.initial_epoch = iso_string_to_epoch_time_object(cfg.initial_epoch)
    logger.info(
        "Validation arc: %s to %s",
        DateTime.from_epoch_time_object(ctx.start_epoch).to_iso_string(),
        DateTime.from_epoch_time_object(ctx.end_epoch).to_iso_string(),
    )

    logger.info("Loading kernels...")
    km: KernelManager = KernelManager(cfg)
    km.download_all_kernels()
    km.furnish()
    logger.info("Kernels loaded and furnished successfully.")

    bodies = get_environment(cfg, ctx)
    accelerations = get_dynamical_model(cfg, ctx, bodies)
    logger.info("Environment and dynamics built.")

    timestep = float(cfg.validation.timestep)
    integrator_type = cfg.integrator.type
    strategy = cfg.validation.get("strategy", "richardson")

    if strategy == "benchmark":
        _run_benchmark(cfg, ctx, bodies, accelerations, integrator_type, timestep)
        return
    if strategy != "richardson":
        raise ValueError(f"Unknown validation strategy: {strategy}")

    half_timestep = timestep / 2.0
    logger.info(
        "Validating integrator '%s' at Δt = %.1f s against Δt/2 = %.1f s.",
        integrator_type,
        timestep,
        half_timestep,
    )

    coarse_history, coarse_time = _propagate(
        cfg, ctx, bodies, accelerations, timestep, integrator_type
    )
    fine_history, fine_time = _propagate(
        cfg, ctx, bodies, accelerations, half_timestep, integrator_type
    )

    # A propagation that terminates at its first epoch means the environment
    # could not be evaluated (usually a missing kernel), not that the model is
    # accurate.  Fail loudly rather than reporting an empty error series.
    if len(coarse_history) < 2 or len(fine_history) < 2:
        raise RuntimeError(
            f"Propagation produced {len(coarse_history)} coarse and "
            f"{len(fine_history)} fine epoch(s); at least 2 are needed to compare. "
            "Check the run log for an ephemeris or kernel error."
        )

    # Compare on the coarse epoch grid: the fine run samples it exactly, because
    # Δt/2 divides Δt.
    coarse_epochs = np.array(sorted(coarse_history.keys()))
    fine_epochs = np.array(sorted(fine_history.keys()))
    coarse_states = np.array([coarse_history[e] for e in coarse_epochs])
    fine_states = np.array([fine_history[e] for e in fine_epochs])

    fine_at_coarse = np.column_stack(
        [np.interp(coarse_epochs, fine_epochs, fine_states[:, i]) for i in range(6)]
    )

    # Drop the boundary epochs.  Both runs start from the same state, so the
    # first difference is exactly zero and would bias the RMS down; the last few
    # carry the integrator's shut-down transient.  ``validation.buffer`` sets
    # how many to drop at each end, and is shared with the benchmark strategy.
    buffer = int(cfg.validation.get("buffer", 0))
    if len(coarse_epochs) <= 2 * buffer:
        raise ValueError(
            f"Buffer of {buffer} epochs leaves nothing to compare out of "
            f"{len(coarse_epochs)} epochs."
        )
    skip_first = buffer
    skip_last = buffer if buffer else 0
    end = len(coarse_epochs) - skip_last
    differences = coarse_states[skip_first:end] - fine_at_coarse[skip_first:end]
    pos_diff_norm = np.linalg.norm(differences[:, :3], axis=1)
    vel_diff_norm = np.linalg.norm(differences[:, 3:], axis=1)

    pos_rms = float(np.sqrt(np.mean(pos_diff_norm**2)))
    vel_rms = float(np.sqrt(np.mean(vel_diff_norm**2)))
    logger.info(
        "Richardson error: position RMS = %.6e m, velocity RMS = %.6e m/s.",
        pos_rms,
        vel_rms,
    )

    npz_path = output_dir / "validation_results.npz"
    np.savez(
        npz_path,
        epochs=coarse_epochs[skip_first:end],
        states_coarse=coarse_states[skip_first:end],
        states_fine=fine_at_coarse[skip_first:end],
        differences=differences,
        pos_diff_norm=pos_diff_norm,
        vel_diff_norm=vel_diff_norm,
        timestep=timestep,
        integrator_type=integrator_type,
        strategy="richardson",
        integration_time=coarse_time + fine_time,
    )
    logger.info("Results saved to %s", npz_path)

    metadata = {
        "dynamics_model": cfg.get("dynamics_model"),
        "strategy": "richardson",
        "integrator_type": integrator_type,
        "timestep": timestep,
        "half_timestep": half_timestep,
        "start_date": cfg.start_date,
        "end_date": cfg.end_date,
        "initial_epoch": cfg.initial_epoch,
        "n_coarse_epochs": len(coarse_epochs),
        "n_fine_epochs": len(fine_epochs),
        "pos_diff_rms": pos_rms,
        "vel_diff_rms": vel_rms,
        "pos_diff_max": float(pos_diff_norm.max()),
        "integration_time": coarse_time + fine_time,
    }
    metadata_path = output_dir / "validation_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Metadata saved to %s", metadata_path)

    logger.info("Integrator validation complete.")


if __name__ == "__main__":
    main()
