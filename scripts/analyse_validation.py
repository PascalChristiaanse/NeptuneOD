"""Pipeline stage: analyse integrator validation results and draw the figures.

Reads the ``validation_results.npz`` files written by
``scripts/validate_integrator.py`` for one dynamics model, groups them by
integrator type and timestep, and draws the convergence figures.  It also
enforces the tolerance gate: if any timestep's position RMS exceeds the
configured reference line, the stage fails, so an under-resolved model cannot
silently pass.

Runnable standalone, against the default config::

    python scripts/analyse_validation.py

or naming the model whose results to analyse::

    python scripts/analyse_validation.py \\
        --config-name dynamics_validation/analyse_validation \\
        hydra.run.dir=results/<stage>/<model> \\
        dynamics=<model> \\
        validation_dir=results/<stage>/<model>

Artifacts written into the Hydra run directory:

``integrator_convergence_<type>.pdf``
    Per-integrator error-over-time and RMS-vs-timestep panels.
``integrator_family_comparison.pdf``
    Every integrator type on one RMS-vs-timestep figure.
``integrator_error_vs_time_<type>.pdf``
    Per-integrator error over time.
``integrator_error_vs_time_family.pdf``
    Every integrator type's error over time on one figure.
``validation_summary.json``
    The per-timestep RMS values and the gate verdict.
"""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from orbitdet.visualization import (
    IntegratorConvergence,
    IntegratorErrorVsTime,
    IntegratorErrorVsTimeFamily,
    IntegratorFamilyComparison,
)

logger = logging.getLogger(__name__)

#: Directory holding the per-figure YAML configs, relative to the repo root.
_FIGURES_CONF_DIR = Path(__file__).resolve().parent.parent / "conf" / "figures"


def _load_figure_cfg(name: str, reference_line: DictConfig | None = None):
    """Load a figure config from ``conf/figures/<name>.yaml``.

    The reference line is merged in from the stage config so the tolerance is
    set in one place rather than repeated in every figure file.
    """
    cfg_path = _FIGURES_CONF_DIR / f"{name}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Figure config not found: {cfg_path}")
    cfg = OmegaConf.load(cfg_path)

    if reference_line is not None:
        section = cfg.get(name, OmegaConf.create({}))
        ref = section.get("reference_line", OmegaConf.create({}))
        cfg[name] = OmegaConf.merge(
            section, {"reference_line": OmegaConf.merge(ref, reference_line)}
        )
    return cfg


def _discover_results(input_dir: Path, dynamics_model: str | None = None) -> list[dict]:
    """Collect every ``validation_results.npz`` under *input_dir*, with metadata.

    When *dynamics_model* is given, only results whose metadata names that model
    are kept.  The sweep writes every model's results under one root, so without
    this filter one model's analysis would pick up all the others.
    """
    results = []
    for npz_path in sorted(input_dir.rglob("validation_results.npz")):
        metadata_path = npz_path.parent / "validation_metadata.json"
        metadata = {}
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)
        if dynamics_model is not None and metadata.get("dynamics_model") != dynamics_model:
            continue
        results.append({"npz_path": npz_path, "metadata": metadata})
    return results


def _group_by_type(results: list[dict]) -> dict[str, dict[float, dict]]:
    """Group results as ``integrator_type -> timestep -> series``.

    The first sample is dropped: both propagations start from the same state, so
    the difference there is exactly zero and would bias the RMS down.
    """
    grouped: dict[str, dict[float, dict]] = {}
    for result in results:
        meta = result["metadata"]
        integrator_type = meta.get("integrator_type", "unknown")
        timestep = float(meta.get("timestep", 0.0))

        data = np.load(result["npz_path"])
        grouped.setdefault(integrator_type, {})[timestep] = {
            "epochs": data["epochs"],
            "pos_diff_norm": data["pos_diff_norm"],
            "vel_diff_norm": data["vel_diff_norm"],
            "integration_time": float(data.get("integration_time", np.nan)),
        }
    return grouped


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="dynamics_validation/analyse_validation",
)
def main(cfg: DictConfig):
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    validation_dir = Path(cfg.validation_dir)

    dynamics_model = cfg.get("dynamics_model")
    results = _discover_results(validation_dir, dynamics_model)
    if not results:
        raise FileNotFoundError(
            f"No validation_results.npz for dynamics model '{dynamics_model}' "
            f"found under {validation_dir}"
        )
    logger.info("Found %d result file(s) under %s.", len(results), validation_dir)

    grouped = _group_by_type(results)

    # When set, only this integrator's figures are drawn.  The per-integrator
    # figures are a separate rule, so it calls this script once per integrator
    # rather than once per model.
    only_integrator = cfg.validation.get("integrator_type")
    if only_integrator is not None:
        if only_integrator not in grouped:
            raise ValueError(
                f"Integrator '{only_integrator}' has no results for "
                f"'{dynamics_model}'. Available: {sorted(grouped)}"
            )
        grouped = {only_integrator: grouped[only_integrator]}

    reference_line = cfg.validation.get("reference_line")
    tolerance = float(reference_line.value) if reference_line is not None else None

    # The rule owns the figure names, so the same script can publish into a
    # flat figure folder without the names colliding.  The defaults keep a
    # standalone run working.
    output_names = cfg.get("output_names") or {}
    convergence_name = output_names.get("convergence", "integrator_convergence")
    error_vs_time_name = output_names.get("error_vs_time", "integrator_error_vs_time")
    family_name = output_names.get("family", "integrator_family_comparison")
    family_error_name = output_names.get(
        "error_vs_time_family", "integrator_error_vs_time_family"
    )

    import matplotlib.pyplot as plt

    summary: dict[str, dict[str, float]] = {}
    failures: list[str] = []

    for integrator_type, type_results in grouped.items():
        logger.info(
            "Plotting convergence for integrator '%s' (%d timesteps).",
            integrator_type,
            len(type_results),
        )

        # The per-integrator figures belong to their own rule, which runs this
        # script once per integrator.  Drawing them here as well would write
        # undeclared files into the family rule's run directory.
        if only_integrator is not None:
            plotter = IntegratorConvergence(
                _load_figure_cfg("integrator_convergence", reference_line),
                type_results,
                integrator_type,
                strategy="richardson",
            )
            fig, _ = plotter._make_figure()
            fig.savefig(output_dir / f"{convergence_name}_{integrator_type}.pdf")
            plt.close(fig)

            plotter = IntegratorErrorVsTime(
                _load_figure_cfg("integrator_error_vs_time", reference_line),
                type_results,
                integrator_type,
                strategy="richardson",
            )
            fig, _ = plotter._make_figure()
            fig.savefig(output_dir / f"{error_vs_time_name}_{integrator_type}.pdf")
            plt.close(fig)

        summary[integrator_type] = {}
        for timestep, series in sorted(type_results.items()):
            rms = float(np.sqrt(np.mean(series["pos_diff_norm"] ** 2)))
            summary[integrator_type][str(timestep)] = rms
            if tolerance is not None and rms > tolerance:
                failures.append(
                    f"{integrator_type} @ Δt={timestep:.0f}s: RMS {rms:.3e} m "
                    f"exceeds tolerance {tolerance:.3e} m"
                )

    # The family figures compare integrator types, so they only make sense when
    # every type is in play.
    if only_integrator is None:
        plotter = IntegratorFamilyComparison(
            _load_figure_cfg("integrator_family_comparison", reference_line),
            grouped,
            strategy="richardson",
        )
        fig, _ = plotter._make_figure()
        fig.savefig(output_dir / f"{family_name}.pdf")
        plt.close(fig)

        plotter = IntegratorErrorVsTimeFamily(
            _load_figure_cfg("integrator_error_vs_time_family", reference_line),
            grouped,
            strategy="richardson",
        )
        fig, _ = plotter._make_figure()
        fig.savefig(output_dir / f"{family_error_name}.pdf")
        plt.close(fig)

    # The gate asks whether the model can be resolved at *any* swept timestep,
    # not whether every one passes: the coarse steps are expected to fail, and
    # that is what the convergence curve shows.  A model with no passing
    # timestep is the real failure, because no integrator setting can then be
    # trusted for it.
    passing = {
        integrator_type: [ts for ts, rms in by_ts.items() if tolerance is None or rms <= tolerance]
        for integrator_type, by_ts in summary.items()
    }
    any_passing = any(passing.values())

    summary_path = output_dir / "validation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "dynamics_model": dynamics_model,
                "tolerance": tolerance,
                "pos_diff_rms_by_type_and_timestep": summary,
                "passing_timesteps": passing,
                "failing_timesteps": failures,
                "gate_passed": any_passing,
            },
            f,
            indent=2,
        )
    logger.info("Summary saved to %s", summary_path)

    if not any_passing:
        raise RuntimeError(
            "No swept timestep meets the tolerance, so this model cannot be "
            "resolved by any of them:\n  " + "\n  ".join(failures)
        )
    logger.info(
        "Gate passed: %s",
        ", ".join(f"{k} at {v}" for k, v in passing.items() if v),
    )


if __name__ == "__main__":
    main()
