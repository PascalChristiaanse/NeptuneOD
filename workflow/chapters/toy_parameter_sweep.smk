""" Toy parameter sweep workflow

Check the parameter-sweep wiring on a seconds-long dataset before committing to
the real run.

It reuses the parameter-sweep rules verbatim through
``use rule ... as ... with:`` and only swaps the configs and the output folder,
so a toy run exercises the same shell commands, the same Hydra overrides and the
same analysis and figure stages as the real sweep.  Nothing here is a
reimplementation.

What is reduced, and why it is still a valid check:

* the observations are four simulated bursts over one year instead of the
  synthetic 1963-2026 collection, so the collection stage takes seconds;
* the estimation is capped at two iterations, so a fit takes seconds;
* the dynamics, kernels and dependent variables are the real ones, so the code
  path a toy fit takes is the code path a real fit takes.

Build the whole toy sweep::

    snakemake --snakefile workflow/Snakefile all_toy_parameter_sweep --cores 4

Build one group only::

    snakemake --snakefile workflow/Snakefile \
        results/toy_parameter_sweep/parameter_sweeps/gravity/specification_curve_gravity.pdf \
        --cores 4

The toy writes under ``results/toy_parameter_sweep``, so it never touches the
real sweep's artifacts.
"""

TOY_FOLDER = f"{RESULTS_ROOT}/toy_parameter_sweep"

TOY_PARAMETER_SWEEP_FOLDER = f"{TOY_FOLDER}/parameter_sweeps"
TOY_COLLECTION_FOLDER = f"{TOY_PARAMETER_SWEEP_FOLDER}/observation_collection"

TOY_COLLECTION_CONFIG = "toy_parameter_sweep/toy_coll_synthetic"
TOY_ESTIMATION_CONFIG = "toy_parameter_sweep/toy_estimation_sweep"


rule all_toy_parameter_sweep:
    """The toy sweep's artifacts: every fit, both tables and both figures."""

    input:
        # The collection every fit consumes.
        f"{TOY_COLLECTION_FOLDER}/observations.tudat",
        # Every specification of both groups, plus the per-group table and
        # figure.  Expanded per group because each group has its own indices.
        [
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{group}/{index}/estimation_output.tudat"
            for group in SWEEP_GROUPS
            for index in SWEEP_PARAMSPACES[group].instance_patterns
        ],
        expand(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
            f"{{sweep_group}}_sweep_comparison_{{style}}.tex",
            sweep_group=SWEEP_GROUPS,
            style=TABLE_STYLES,
        ),
        expand(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/specification_curve/"
            f"toy_parameter_sweep_specification_curve_{{sweep_group}}.pdf",
            sweep_group=SWEEP_GROUPS,
        ),
        # The RSW figures, one per fit plus one overlay per group.
        [
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{group}/{index}/figures/rsw_correlations/"
            f"toy_parameter_sweep_rsw_correlations_{group}_{index}.pdf"
            for group in SWEEP_GROUPS
            for index in SWEEP_PARAMSPACES[group].instance_patterns
        ],
        [
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{group}/{index}/figures/rsw_sweep/"
            f"toy_parameter_sweep_rsw_sweep_{group}_{index}.pdf"
            for group in SWEEP_GROUPS
            for index in SWEEP_PARAMSPACES[group].instance_patterns
        ],
        expand(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/rsw_sweep/"
            f"toy_parameter_sweep_rsw_sweep_{{sweep_group}}.pdf",
            sweep_group=SWEEP_GROUPS,
        ),


# -- Reused parameter-sweep rules -------------------------------------------
#
# Each ``use rule`` below overrides only what makes the rule toy-sized: the
# config name, the output folder and the observation path.  The shell command,
# the wildcard constraints and the Hydra override logic stay the real ones,
# so a toy run cannot pass while the real rule is broken.

use rule generate_parameter_sweep_observations as generate_toy_observations with:
    input:
        python_dependencies("scripts/generate_observation_collection.py"),
        hydra_dependencies(f"conf/{TOY_COLLECTION_CONFIG}.yaml"),
    output:
        f"{TOY_COLLECTION_FOLDER}/observations.tudat",
        f"{TOY_COLLECTION_FOLDER}/standard_frame.parquet",
    params:
        config_name=TOY_COLLECTION_CONFIG,
        folder=TOY_COLLECTION_FOLDER,
    log:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/generate_observations.log",


use rule estimate_parameter_sweep as estimate_toy_parameter_sweep with:
    input:
        python_dependencies("scripts/solve_estimation.py"),
        hydra_dependencies(f"conf/{TOY_ESTIMATION_CONFIG}.yaml"),
        f"{TOY_COLLECTION_FOLDER}/observations.tudat",
        f"{TOY_COLLECTION_FOLDER}/standard_frame.parquet",
    output:
        touch(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_output.tudat"
        ),
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_log.log",
        touch(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/final_iteration_simulation_results.tudat"
        ),
    params:
        override=lambda wildcards: (
            "+estimation.parameters_to_estimate={"
            + ",".join(
                f"{key}:{str(value).lower()}"
                for key, value in {
                    "initial_state": True,
                    **sweep_parameters(wildcards.sweep_group, wildcards),
                }.items()
            )
            + "}"
        ),
        config_name=TOY_ESTIMATION_CONFIG,
        folder=TOY_PARAMETER_SWEEP_FOLDER,
        observations=f"{TOY_COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{TOY_COLLECTION_FOLDER}/standard_frame.parquet",
    log:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimate.log",


use rule analyse_parameter_sweep as analyse_toy_parameter_sweep with:
    input:
        python_dependencies("scripts/analyse_parameter_sweep.py"),
        hydra_dependencies("conf/parameter_sweeps/analyse_parameter_sweep.yaml"),
        "conf/parameter_sweeps/table_sweep_comparison.yaml",
        estimation_outputs=lambda wildcards: expand(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{{sweep_spec}}/estimation_output.tudat",
            sweep_spec=list(SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns),
        ),
        estimation_logs=lambda wildcards: expand(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{{sweep_spec}}/estimation_log.log",
            sweep_spec=list(SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns),
        ),
    output:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
        f"{{sweep_group}}_sweep_comparison.csv",
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
        f"{{sweep_group}}_sweep_comparison.md",
        [
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
            f"{{sweep_group}}_sweep_comparison_{style}.tex"
            for style in TABLE_STYLES
        ],
    params:
        folder=lambda wildcards: (
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/tables/sweep_comparison"
        ),
        table_config="conf/parameter_sweeps/table_sweep_comparison.yaml",
        sweep_csv=lambda wildcards: f"conf/parameter_sweeps/{wildcards.sweep_group}.csv",
    log:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/analyse.log",


use rule plot_parameter_sweep as plot_toy_parameter_sweep with:
    input:
        python_dependencies("scripts/plot_sweep_figure.py"),
        lambda wildcards: hydra_dependencies(
            f"conf/parameter_sweeps/fig_specification_curve_{wildcards.sweep_group}.yaml"
        ),
        sweep_table=f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
        f"{{sweep_group}}_sweep_comparison.csv",
    output:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/specification_curve/"
        f"toy_parameter_sweep_specification_curve_{{sweep_group}}.pdf",
    params:
        folder=TOY_PARAMETER_SWEEP_FOLDER,
        config_name=lambda wildcards: (
            f"parameter_sweeps/fig_specification_curve_{wildcards.sweep_group}"
        ),
        output_file=lambda wildcards: (
            f"toy_parameter_sweep_specification_curve_{wildcards.sweep_group}.pdf"
        ),
    log:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/specification_curve/specification_curve.log",


use rule rsw_correlations_parameter_sweep as rsw_correlations_toy_parameter_sweep with:
    input:
        python_dependencies("scripts/plot_estimation_figure.py"),
        lambda wildcards: hydra_dependencies(
            f"conf/parameter_sweeps/fig_rsw_correlations_sweep_{wildcards.sweep_group}.yaml"
        ),
        estimation_output=(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_output.tudat"
        ),
    output:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/figures/rsw_correlations/"
        f"toy_parameter_sweep_rsw_correlations_{{sweep_group}}_{{sweep_spec}}.pdf",
    params:
        folder=TOY_PARAMETER_SWEEP_FOLDER,
        config_name=lambda wildcards: (
            f"parameter_sweeps/fig_rsw_correlations_sweep_{wildcards.sweep_group}"
        ),
        output_file=lambda wildcards: (
            f"toy_parameter_sweep_rsw_correlations_"
            f"{wildcards.sweep_group}_{wildcards.sweep_spec}.pdf"
        ),
    log:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/figures/rsw_correlations/rsw_correlations.log",


use rule rsw_parameter_sweep as rsw_toy_parameter_sweep with:
    input:
        python_dependencies("scripts/plot_simulation_figure.py"),
        lambda wildcards: hydra_dependencies(
            f"conf/parameter_sweeps/fig_rsw_sweep_{wildcards.sweep_group}.yaml"
        ),
        lambda wildcards: f"conf/parameter_sweeps/{wildcards.sweep_group}.csv",
        simulation_results=lambda wildcards: expand(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{{sweep_spec}}/final_iteration_simulation_results.tudat",
            sweep_spec=list(SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns),
        ),
    output:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/rsw_sweep/"
        f"toy_parameter_sweep_rsw_sweep_{{sweep_group}}.pdf",
    params:
        folder=TOY_PARAMETER_SWEEP_FOLDER,
        config_name=lambda wildcards: f"parameter_sweeps/fig_rsw_sweep_{wildcards.sweep_group}",
        output_file=lambda wildcards: (
            f"toy_parameter_sweep_rsw_sweep_{wildcards.sweep_group}.pdf"
        ),
        results=lambda wildcards: ",".join(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{spec}/final_iteration_simulation_results.tudat"
            for spec in SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns
        ),
        labels=lambda wildcards: json.dumps(
            [
                " + ".join(key for key, enabled in row.items() if enabled) or "state only"
                for row in pd.read_csv(
                    f"conf/parameter_sweeps/{wildcards.sweep_group}.csv"
                ).to_dict("records")
            ]
        ),
    log:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/rsw_sweep/rsw_sweep.log",


use rule rsw_parameter_sweep_fit as rsw_toy_parameter_sweep_fit with:
    input:
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/parameter_sweeps/fig_rsw_sweep_fit.yaml"),
        simulation_result=(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/final_iteration_simulation_results.tudat"
        ),
    output:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/figures/rsw_sweep/"
        f"toy_parameter_sweep_rsw_sweep_{{sweep_group}}_{{sweep_spec}}.pdf",
    params:
        folder=TOY_PARAMETER_SWEEP_FOLDER,
        config_name="parameter_sweeps/fig_rsw_sweep_fit",
        output_file=lambda wildcards: (
            f"toy_parameter_sweep_rsw_sweep_{wildcards.sweep_group}_{wildcards.sweep_spec}.pdf"
        ),
    log:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/figures/rsw_sweep/rsw_sweep.log",
