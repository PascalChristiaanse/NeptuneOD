""" Dynamics validation workflow

Validate the integrator settings of each dynamics model by Richardson
extrapolation, and gate the result on a position-error tolerance.

The sweep is driven by ``conf/dynamics_validation/integrator_sweep.csv``: one
row per (dynamics model, integrator type, timestep) combination to validate.
Editing that file is how the grid is chosen, so the models, integrators and
timesteps are explicit rather than auto-detected.
"""

import pandas as pd
from snakemake.utils import Paramspace

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

DYNAMICS_VALIDATION_FOLDER = f"{RESULTS_ROOT}/dynamics_validation"

#: The columns the sweep is defined by.  The CSV is edited by hand (and often
#: re-saved from a spreadsheet), which appends empty trailing columns; only
#: these three are read, so that cannot break the sweep.
SWEEP_COLUMNS = ["dynamics_model", "integrator_type", "timestep", "strategy"]


def _read_sweep_csv(path: str) -> pd.DataFrame:
    """Read the sweep CSV, keeping only the defined columns and dropping blanks."""
    frame = pd.read_csv(path)
    missing = [column for column in SWEEP_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing column(s): {', '.join(missing)}")
    frame = frame[SWEEP_COLUMNS].dropna(how="any")
    if frame.empty:
        raise ValueError(f"{path} defines no sweep rows.")
    # A column with any blank cell is read as float, which would render the
    # timestep wildcard as "1800.0".  Timesteps are whole seconds.
    frame["timestep"] = frame["timestep"].astype(int)
    return frame


#: The sweep specification.  ``dynamics_model``, ``integrator_type`` and
#: ``timestep`` are the CSV columns; ``sweep_spec`` is the single wildcard they
#: collapse into.
INTEGRATOR_SWEEP = Paramspace(
    _read_sweep_csv("conf/dynamics_validation/integrator_sweep.csv"),
    filename_params="*",
    single_wildcard="sweep_spec",
    # ``~`` is Paramspace's default, but Hydra's override grammar rejects it.
    param_sep="-",
)

#: Kernel set each dynamics model needs.  The inner-moon models resolve the
#: moons' ephemerides, and Hippocamp is only in ``nep098`` (with the name/ID
#: mapping in ``data/spice/neptune_satellites.tf``), so they cannot use the
#: default ``jacobson2009`` set.
KERNELS_FOR_DYNAMICS = {
    "jacobson2009": "jacobson2009",
    "jacobson2009_point_mass_moons": "nep098",
    # "jacobson2009_ring_approximation": "nep098",
    "Wang2023": "jacobson2009",
}

#: Every integrator type the sweep covers, in CSV order.
INTEGRATOR_TYPES = list(
    dict.fromkeys(
        INTEGRATOR_SWEEP.instance({"sweep_spec": spec})["integrator_type"]
        for spec in INTEGRATOR_SWEEP.instance_patterns
    )
)

#: Every dynamics model the sweep covers, in CSV order.
DYNAMICS_MODELS = list(
    dict.fromkeys(
        INTEGRATOR_SWEEP.instance({"sweep_spec": spec})["dynamics_model"]
        for spec in INTEGRATOR_SWEEP.instance_patterns
    )
)


def _sweep_value(wildcards, column: str):
    """Return one column of the sweep row the wildcards select."""
    return INTEGRATOR_SWEEP.instance(wildcards)[column]


def _integrators_for(dynamics_model: str) -> list[str]:
    """Return every integrator type swept for *dynamics_model*."""
    return list(
        dict.fromkeys(
            INTEGRATOR_SWEEP.instance({"sweep_spec": spec})["integrator_type"]
            for spec in _specs_for(dynamics_model)
        )
    )


def _specs_for(dynamics_model: str, integrator_type: str | None = None) -> list[str]:
    """Return the sweep specifications for *dynamics_model*.

    When *integrator_type* is given, only that integrator's specifications are
    returned, which is what the per-integrator figure rule needs.
    """
    specs = []
    for spec in INTEGRATOR_SWEEP.instance_patterns:
        row = INTEGRATOR_SWEEP.instance({"sweep_spec": spec})
        if row["dynamics_model"] != dynamics_model:
            continue
        if integrator_type is not None and row["integrator_type"] != integrator_type:
            continue
        specs.append(spec)
    return specs


rule validate_integrator:
    """Validate one dynamics model at one timestep by Richardson extrapolation."""

    input:
        python_dependencies("scripts/validate_integrator.py"),
        lambda wildcards: hydra_dependencies(
            "conf/dynamics_validation/validate_integrator.yaml",
            overrides=[
                f"dynamics={_sweep_value(wildcards, 'dynamics_model')}",
                f"kernels={KERNELS_FOR_DYNAMICS[_sweep_value(wildcards, 'dynamics_model')]}",
            ],
        ),

    output:
        f"{DYNAMICS_VALIDATION_FOLDER}/{{sweep_spec}}/validation_results.npz",
        f"{DYNAMICS_VALIDATION_FOLDER}/{{sweep_spec}}/validation_metadata.json",

    wildcard_constraints:
        sweep_spec=r"[A-Za-z0-9_-]+",

    params:
        dynamics_model=lambda wildcards: _sweep_value(wildcards, "dynamics_model"),
        integrator_type=lambda wildcards: _sweep_value(wildcards, "integrator_type"),
        timestep=lambda wildcards: _sweep_value(wildcards, "timestep"),
        strategy=lambda wildcards: _sweep_value(wildcards, "strategy"),
        kernels=lambda wildcards: KERNELS_FOR_DYNAMICS[
            _sweep_value(wildcards, "dynamics_model")
        ],

    log:
        f"{DYNAMICS_VALIDATION_FOLDER}/{{sweep_spec}}/validate.log",

    shell:
        """
        {PYTHON} scripts/validate_integrator.py \
            --config-name dynamics_validation/validate_integrator \
            hydra.run.dir={DYNAMICS_VALIDATION_FOLDER}/{wildcards.sweep_spec} \
            dynamics={params.dynamics_model} \
            kernels={params.kernels} \
            dynamics_model={params.dynamics_model} \
            integrator.type={params.integrator_type} \
            validation.timestep={params.timestep} \
            validation.strategy={params.strategy} \
            > {log} 2>&1
        """


rule analyse_validation:
    """Summarise one dynamics model's results and enforce the tolerance gate.

    Draws the family figures, which compare integrator types, and writes the
    summary the gate is recorded in.  The per-integrator figures are a separate
    rule, so a change to one integrator's plot does not re-run this.
    """

    input:
        python_dependencies("scripts/analyse_validation.py"),
        hydra_dependencies("conf/dynamics_validation/analyse_validation.yaml"),
        lambda wildcards: expand(
            f"{DYNAMICS_VALIDATION_FOLDER}/{{sweep_spec}}/validation_results.npz",
            sweep_spec=_specs_for(wildcards.dynamics_model),
        ),

    output:
        f"{DYNAMICS_VALIDATION_FOLDER}/{{dynamics_model}}/figures/family/"
        f"dynamics_validation_integrator_family_comparison_{{dynamics_model}}.pdf",
        f"{DYNAMICS_VALIDATION_FOLDER}/{{dynamics_model}}/figures/family/"
        f"dynamics_validation_integrator_error_vs_time_family_{{dynamics_model}}.pdf",
        f"{DYNAMICS_VALIDATION_FOLDER}/{{dynamics_model}}/validation_summary.json",

    wildcard_constraints:
        dynamics_model="|".join(DYNAMICS_MODELS),

    params:
        validation_dir=lambda wildcards: DYNAMICS_VALIDATION_FOLDER,
        dynamics_model=lambda wildcards: wildcards.dynamics_model,
        # The script names its figures from these, so the rule owns the names
        # and the files stay unique across the flat figure upload.
        output_names=lambda wildcards: (
            "+output_names={"
            f"family:dynamics_validation_integrator_family_comparison_{wildcards.dynamics_model},"
            f"error_vs_time_family:dynamics_validation_integrator_error_vs_time_family_{wildcards.dynamics_model}"
            "}"
        ),

    log:
        f"{DYNAMICS_VALIDATION_FOLDER}/{{dynamics_model}}/analyse.log",

    shell:
        """
        {PYTHON} scripts/analyse_validation.py \
            --config-name dynamics_validation/analyse_validation \
            hydra.run.dir={DYNAMICS_VALIDATION_FOLDER}/{wildcards.dynamics_model}/figures/family \
            validation_dir={params.validation_dir} \
            dynamics_model={params.dynamics_model} \
            '{params.output_names}' \
            > {log} 2>&1
        """


rule plot_integrator_validation:
    """Draw the convergence and error-over-time figures for one integrator type.

    One figure pair per (dynamics model, integrator type), so a model that is
    swept with several integrators gets one pair each.
    """

    input:
        python_dependencies("scripts/analyse_validation.py"),
        hydra_dependencies("conf/dynamics_validation/analyse_validation.yaml"),
        lambda wildcards: expand(
            f"{DYNAMICS_VALIDATION_FOLDER}/{{sweep_spec}}/validation_results.npz",
            sweep_spec=_specs_for(wildcards.dynamics_model, wildcards.integrator_type),
        ),

    output:
        f"{DYNAMICS_VALIDATION_FOLDER}/{{dynamics_model}}/figures/{{integrator_type}}/"
        f"dynamics_validation_integrator_convergence_{{dynamics_model}}_{{integrator_type}}.pdf",
        f"{DYNAMICS_VALIDATION_FOLDER}/{{dynamics_model}}/figures/{{integrator_type}}/"
        f"dynamics_validation_integrator_error_vs_time_{{dynamics_model}}_{{integrator_type}}.pdf",

    wildcard_constraints:
        dynamics_model="|".join(DYNAMICS_MODELS),
        integrator_type="|".join(INTEGRATOR_TYPES),

    params:
        validation_dir=lambda wildcards: DYNAMICS_VALIDATION_FOLDER,
        dynamics_model=lambda wildcards: wildcards.dynamics_model,
        integrator_type=lambda wildcards: wildcards.integrator_type,
        # The script names its figures from these, so the rule owns the names
        # and the files stay unique across the flat figure upload.
        output_names=lambda wildcards: (
            "+output_names={"
            f"convergence:dynamics_validation_integrator_convergence_{wildcards.dynamics_model},"
            f"error_vs_time:dynamics_validation_integrator_error_vs_time_{wildcards.dynamics_model}"
            "}"
        ),

    log:
        f"{DYNAMICS_VALIDATION_FOLDER}/{{dynamics_model}}/plot_{{integrator_type}}.log",

    shell:
        """
        {PYTHON} scripts/analyse_validation.py \
            --config-name dynamics_validation/analyse_validation \
            hydra.run.dir={DYNAMICS_VALIDATION_FOLDER}/{wildcards.dynamics_model}/figures/{wildcards.integrator_type} \
            validation_dir={params.validation_dir} \
            dynamics_model={params.dynamics_model} \
            validation.integrator_type={params.integrator_type} \
            '{params.output_names}' \
            > {log} 2>&1
        """


rule all_dynamics_validation:
    input:
        expand(
            f"{DYNAMICS_VALIDATION_FOLDER}/{{sweep_spec}}/validation_results.npz",
            sweep_spec=list(INTEGRATOR_SWEEP.instance_patterns),
        ),
        expand(
            f"{DYNAMICS_VALIDATION_FOLDER}/{{dynamics_model}}/validation_summary.json",
            dynamics_model=DYNAMICS_MODELS,
        ),
        # One convergence and one error-over-time figure per (model, integrator).
        [
            f"{DYNAMICS_VALIDATION_FOLDER}/{model}/figures/{integrator}/"
            f"dynamics_validation_integrator_{figure}_{model}_{integrator}.pdf"
            for model in DYNAMICS_MODELS
            for integrator in _integrators_for(model)
            for figure in ("convergence", "error_vs_time")
        ],
        # The two family figures, one pair per model.
        [
            f"{DYNAMICS_VALIDATION_FOLDER}/{model}/figures/family/"
            f"dynamics_validation_{figure}_{model}.pdf"
            for model in DYNAMICS_MODELS
            for figure in ("integrator_family_comparison", "integrator_error_vs_time_family")
        ],
