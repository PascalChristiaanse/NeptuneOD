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
        f"{POLE_COMPARISON_FOLDER}/figures/rsw_prop_two_poles/pole_comparison_rsw_prop_two_poles.pdf",

    params:
        results=",".join(
            expand(
                f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
                pole_model=POLE_MODELS,
            )
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="pole_comparison_rsw_prop_two_poles.pdf",

    log:
        f"{POLE_COMPARISON_FOLDER}/figures/rsw_prop_two_poles/rsw_prop_two_poles.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name pole_comparison/fig_rsw_prop_two_poles \
            hydra.run.dir={POLE_COMPARISON_FOLDER}/figures/rsw_prop_two_poles \
            +simulation_results=[{params.results}] \
            +output_file={params.output_file} \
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
        f"{POLE_COMPARISON_FOLDER}/figures/keplerian_prop_two_poles/pole_comparison_keplerian_prop_two_poles.pdf",

    params:
        results=",".join(
            expand(
                f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
                pole_model=POLE_MODELS,
            )
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="pole_comparison_keplerian_prop_two_poles.pdf",

    log:
        f"{POLE_COMPARISON_FOLDER}/figures/keplerian_prop_two_poles/keplerian_prop_two_poles.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name pole_comparison/fig_keplerian_prop_two_poles \
            hydra.run.dir={POLE_COMPARISON_FOLDER}/figures/keplerian_prop_two_poles \
            +simulation_results=[{params.results}] \
            +output_file={params.output_file} \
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
        f"{POLE_COMPARISON_FOLDER}/figures/equinoctial_prop_two_poles/pole_comparison_equinoctial_prop_two_poles.pdf",

    params:
        # Every pole model's result, in POLE_MODELS order.  The figure config's
        # ``labels`` must list them in this same order.
        results=",".join(
            expand(
                f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
                pole_model=POLE_MODELS,
            )
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="pole_comparison_equinoctial_prop_two_poles.pdf",

    log:
        f"{POLE_COMPARISON_FOLDER}/figures/equinoctial_prop_two_poles/equinoctial_prop_two_poles.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name pole_comparison/fig_equinoctial_prop_two_poles \
            hydra.run.dir={POLE_COMPARISON_FOLDER}/figures/equinoctial_prop_two_poles \
            +simulation_results=[{params.results}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule equinoctial_between_pole_models:
    """Modified equinoctial elements of the propagated state, IAU pole minus Jacobson pole."""

    input:
        expand(
            f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
            pole_model=POLE_MODELS,
        ),
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/pole_comparison/fig_equinoctial_between_pole_models.yaml"),

    output:
        f"{POLE_COMPARISON_FOLDER}/figures/equinoctial_between_pole_models/pole_comparison_equinoctial_between_pole_models.pdf",

    params:
        # The first pole model is the reference; the rest are subtracted from
        # it.  The figure config's ``labels`` must list the comparisons in this
        # same order.
        reference=f"{POLE_COMPARISON_FOLDER}/{POLE_MODELS[0]}/propagation_result.tudat",
        comparisons=",".join(
            f"{POLE_COMPARISON_FOLDER}/{pole_model}/propagation_result.tudat"
            for pole_model in POLE_MODELS[1:]
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="pole_comparison_equinoctial_between_pole_models.pdf",

    log:
        f"{POLE_COMPARISON_FOLDER}/figures/equinoctial_between_pole_models/equinoctial_between_pole_models.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name pole_comparison/fig_equinoctial_between_pole_models \
            hydra.run.dir={POLE_COMPARISON_FOLDER}/figures/equinoctial_between_pole_models \
            simulation_result={params.reference} \
            +simulation_results=[{params.comparisons}] \
            +output_file={params.output_file} \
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
        f"{POLE_COMPARISON_FOLDER}/figures/rsw_between_pole_models/pole_comparison_rsw_between_pole_models.pdf",

    params:
        reference=f"{POLE_COMPARISON_FOLDER}/{POLE_MODELS[0]}/propagation_result.tudat",
        comparisons=",".join(
            f"{POLE_COMPARISON_FOLDER}/{pole_model}/propagation_result.tudat"
            for pole_model in POLE_MODELS[1:]
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="pole_comparison_rsw_between_pole_models.pdf",

    log:
        f"{POLE_COMPARISON_FOLDER}/figures/rsw_between_pole_models/rsw_between_pole_models.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name pole_comparison/fig_rsw_between_pole_models \
            hydra.run.dir={POLE_COMPARISON_FOLDER}/figures/rsw_between_pole_models \
            simulation_result={params.reference} \
            +simulation_results=[{params.comparisons}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule all_pole_comparison:
    input:
        expand(
            f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",
            pole_model=POLE_MODELS,
        ),
        f"{POLE_COMPARISON_FOLDER}/figures/rsw_prop_two_poles/pole_comparison_rsw_prop_two_poles.pdf",
        f"{POLE_COMPARISON_FOLDER}/figures/keplerian_prop_two_poles/pole_comparison_keplerian_prop_two_poles.pdf",
        f"{POLE_COMPARISON_FOLDER}/figures/equinoctial_prop_two_poles/pole_comparison_equinoctial_prop_two_poles.pdf",
        f"{POLE_COMPARISON_FOLDER}/figures/equinoctial_between_pole_models/pole_comparison_equinoctial_between_pole_models.pdf",
        f"{POLE_COMPARISON_FOLDER}/figures/rsw_between_pole_models/pole_comparison_rsw_between_pole_models.pdf",
