""" Pole comparison workflow

Investigate the effect of Neptune's pole model on the orbit of Triton.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

POLE_COMPARISON_FOLDER = f"{RESULTS_ROOT}/pole_comparison"

rule propagate_trajectory_pole_sweep:
    input:
        python_dependencies("scripts/propagate_trajectory.py"),
        hydra_dependencies("conf/pole_comparison/prefit_propagation.yaml"),

    output:
        f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",

    wildcard_constraints:
        pole_model="|".join(POLE_MODELS),

    log:
        f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagate.log",

    shell:
        """
        {PYTHON} scripts/propagate_trajectory.py \
            --config-name pole_comparison/prefit_propagation \
            hydra.run.dir={POLE_COMPARISON_FOLDER}/{wildcards.pole_model} \
            bodies_to_create.Neptune.rotation_model.type={wildcards.pole_model} \
            > {log} 2>&1
        """


rule rsw_prop_two_poles:
    """RSW separation for every pole model, overlaid on one figure."""

    input:
        expand(
            f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
            pole_model=POLE_MODELS,
        ),
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/pole_comparison/fig_rsw_prop_two_poles.yaml"),

    output:
        f"{POLE_COMPARISON_FOLDER}/rsw_prop_two_poles.pdf",

    params:
        results=",".join(
            expand(
                f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
                pole_model=POLE_MODELS,
            )
        ),

    log:
        f"{POLE_COMPARISON_FOLDER}/rsw_prop_two_poles.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name pole_comparison/fig_rsw_prop_two_poles \
            hydra.run.dir={POLE_COMPARISON_FOLDER} \
            +simulation_results=[{params.results}] \
            > {log} 2>&1
        """


rule keplerian_prop_two_poles:
    """Keplerian elements wrt Triton spice for every pole model, overlaid on one figure."""

    input:
        expand(
            f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
            pole_model=POLE_MODELS,
        ),
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/pole_comparison/fig_keplerian_prop_two_poles.yaml"),

    output:
        f"{POLE_COMPARISON_FOLDER}/keplerian_prop_two_poles.pdf",

    params:
        results=",".join(
            expand(
                f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
                pole_model=POLE_MODELS,
            )
        ),

    log:
        f"{POLE_COMPARISON_FOLDER}/keplerian_prop_two_poles.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name pole_comparison/fig_keplerian_prop_two_poles \
            hydra.run.dir={POLE_COMPARISON_FOLDER} \
            +simulation_results=[{params.results}] \
            > {log} 2>&1
        """


rule equinoctial_prop_two_poles:
    """Modified equinoctial elements wrt Triton spice, one line per pole model."""

    input:
        expand(
            f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
            pole_model=POLE_MODELS,
        ),
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/pole_comparison/fig_equinoctial_prop_two_poles.yaml"),

    output:
        f"{POLE_COMPARISON_FOLDER}/equinoctial_prop_two_poles.pdf",

    params:
        # Every pole model's result, in POLE_MODELS order.  The figure config's
        # ``labels`` must list them in this same order.
        results=",".join(
            expand(
                f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
                pole_model=POLE_MODELS,
            )
        ),

    log:
        f"{POLE_COMPARISON_FOLDER}/equinoctial_prop_two_poles.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name pole_comparison/fig_equinoctial_prop_two_poles \
            hydra.run.dir={POLE_COMPARISON_FOLDER} \
            +simulation_results=[{params.results}] \
            > {log} 2>&1
        """


rule rsw_between_pole_models:
    """RSW separation between the two pole models over time."""

    input:
        expand(
            f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
            pole_model=POLE_MODELS,
        ),
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/pole_comparison/fig_rsw_between_pole_models.yaml"),

    output:
        f"{POLE_COMPARISON_FOLDER}/rsw_between_pole_models.pdf",

    params:
        reference=f"{POLE_COMPARISON_FOLDER}/{POLE_MODELS[0]}/propagation_result.tudat",
        comparisons=",".join(
            f"{POLE_COMPARISON_FOLDER}/{pole_model}/propagation_result.tudat"
            for pole_model in POLE_MODELS[1:]
        ),

    log:
        f"{POLE_COMPARISON_FOLDER}/rsw_between_pole_models.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name pole_comparison/fig_rsw_between_pole_models \
            hydra.run.dir={POLE_COMPARISON_FOLDER} \
            simulation_result={params.reference} \
            +simulation_results=[{params.comparisons}] \
            > {log} 2>&1
        """


rule all_pole_comparison:
    input:
        expand(
            f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
            pole_model=POLE_MODELS,
        ),
        f"{POLE_COMPARISON_FOLDER}/rsw_prop_two_poles.pdf",
        f"{POLE_COMPARISON_FOLDER}/keplerian_prop_two_poles.pdf",
        f"{POLE_COMPARISON_FOLDER}/equinoctial_prop_two_poles.pdf",
        f"{POLE_COMPARISON_FOLDER}/rsw_between_pole_models.pdf",
