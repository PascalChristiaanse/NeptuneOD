""" Initial state estimation workflow

Fit Triton's initial state to synthetic observations, once per Neptune pole
model, and draw the resulting figures and tables.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

#: The dynamics models the initial state is fitted for.  These are the
#: interior-moon variants, so the fit sees the same dynamical models the
#: interior-moon influence stage propagates.
DYNAMICS_MODELS = [
    "jacobson2009",
    "jacobson2009_point_mass_moons",
    # "jacobson2009_ring_approximation",
    "Wang2023",
]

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


rule generate_synthetic_observations:
    """Generate synthetic observations for the initial state estimation."""

    input:
        python_dependencies("scripts/generate_observation_collection.py"),
        hydra_dependencies("conf/initial_state_estimation/coll_synthetic_3d_point.yaml"),

    output:
        f"{INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat",
        f"{INITIAL_ESTIMATION_FOLDER}/prefit_standard_frame.parquet",

    params:
        # Everything the shell needs is a param, so the toy pipeline can reuse
        # this rule with ``use rule ... as ... with:`` instead of duplicating it.
        config_name="initial_state_estimation/coll_synthetic_3d_point",
        folder=INITIAL_ESTIMATION_FOLDER,
        observations="prefit_observations",
        standard_frame="prefit_standard_frame.parquet",

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/generate_synthetic_observations.log",

    shell:
        """
        {PYTHON} scripts/generate_observation_collection.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            output.observations={params.observations} \
            output.standard_frame={params.standard_frame} \
            > {log} 2>&1
        """


rule estimate_initial_state:
    """Fit the Triton initial state once per pole model and dynamics model.

    Both the pole model and the dynamics model change the geometry the
    observations are compared against, so every combination is a separate
    experiment rather than a repeat of the same one.
    """

    input:
        python_dependencies("scripts/solve_estimation.py"),
        lambda wildcards: hydra_dependencies(
            "conf/initial_state_estimation/estimation_pole_models.yaml",
            overrides=[
                f"dynamics={wildcards.dynamics_model}",
                f"kernels={KERNELS_FOR_DYNAMICS[wildcards.dynamics_model]}",
            ],
        ),
        f"{INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat",
        f"{INITIAL_ESTIMATION_FOLDER}/prefit_standard_frame.parquet",

    output:
        # ``touch()`` for the same reason as the sweep rule: a diverged fit
        # writes no artifacts, and the stage records the divergence instead.
        touch(
            f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimation_output.tudat"
        ),
        touch(
            f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/final_iteration_simulation_results.tudat"
        ),
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimation_log.log",

    wildcard_constraints:
        pole_model="|".join(POLE_MODELS),
        dynamics_model="|".join(DYNAMICS_MODELS),

    params:
        kernels=lambda wildcards: KERNELS_FOR_DYNAMICS[wildcards.dynamics_model],

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimate.log",

    shell:
        """
        {PYTHON} scripts/solve_estimation.py \
            --config-name initial_state_estimation/estimation_pole_models \
            hydra.run.dir={INITIAL_ESTIMATION_FOLDER}/{wildcards.pole_model}/{wildcards.dynamics_model} \
            observations={INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat \
            standard_frame={INITIAL_ESTIMATION_FOLDER}/prefit_standard_frame.parquet \
            bodies_to_create.Neptune.rotation_model.type={wildcards.pole_model} \
            dynamics={wildcards.dynamics_model} \
            kernels={params.kernels} \
            > {log} 2>&1
        """


rule rsw_initial_state_two_poles:
    """RSW separation for the two pole models' fits, one figure per dynamics model."""

    input:
        expand(
            f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/final_iteration_simulation_results.tudat",
            pole_model=POLE_MODELS,
            allow_missing=True,
        ),
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/initial_state_estimation/fig_rsw_initial_state_two_poles.yaml"),

    output:
        f"{INITIAL_ESTIMATION_FOLDER}/figures/rsw_initial_state_two_poles/"
        f"initial_state_estimation_rsw_initial_state_two_poles_{{dynamics_model}}.pdf",

    wildcard_constraints:
        dynamics_model="|".join(DYNAMICS_MODELS),

    params:
        results=",".join(
            expand(
                f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/final_iteration_simulation_results.tudat",
                pole_model=POLE_MODELS,
                allow_missing=True,
            )
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"initial_state_estimation_rsw_initial_state_two_poles_{wildcards.dynamics_model}.pdf"
        ),

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/figures/rsw_initial_state_two_poles/"
        f"rsw_initial_state_two_poles_{{dynamics_model}}.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name initial_state_estimation/fig_rsw_initial_state_two_poles \
            hydra.run.dir={INITIAL_ESTIMATION_FOLDER}/figures/rsw_initial_state_two_poles \
            +simulation_results=[{params.results}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule rsw_initial_state_dynamics_models:
    """RSW separation for every dynamics model's fit, one figure per pole model.

    The mirror image of ``rsw_initial_state_two_poles``: that rule holds the
    dynamics model fixed and overlays the two pole models, this one holds the
    pole model fixed and overlays the four dynamics models.
    """

    input:
        expand(
            f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/final_iteration_simulation_results.tudat",
            dynamics_model=DYNAMICS_MODELS,
            allow_missing=True,
        ),
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies(
            "conf/initial_state_estimation/fig_rsw_initial_state_dynamics_models.yaml"
        ),

    output:
        f"{INITIAL_ESTIMATION_FOLDER}/figures/rsw_initial_state_dynamics_models/"
        f"initial_state_estimation_rsw_initial_state_dynamics_models_{{pole_model}}.pdf",

    wildcard_constraints:
        pole_model="|".join(POLE_MODELS),

    params:
        results=",".join(
            expand(
                f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/final_iteration_simulation_results.tudat",
                dynamics_model=DYNAMICS_MODELS,
                allow_missing=True,
            )
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"initial_state_estimation_rsw_initial_state_dynamics_models_{wildcards.pole_model}.pdf"
        ),

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/figures/rsw_initial_state_dynamics_models/"
        f"rsw_initial_state_dynamics_models_{{pole_model}}.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name initial_state_estimation/fig_rsw_initial_state_dynamics_models \
            hydra.run.dir={INITIAL_ESTIMATION_FOLDER}/figures/rsw_initial_state_dynamics_models \
            +simulation_results=[{params.results}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule rsw_correlations:
    """RSW covariance/correlation corner plot for each pole model's initial state estimate.

    The plotter rotates the covariance into the RSW frame, so it rebuilds the
    system of bodies.  The stage config composes the estimation config and the
    rule overrides the pole model, so the frame is the one the fit used.
    """

    input:
        python_dependencies("scripts/plot_estimation_figure.py"),
        # The figure config is the root config, so hydra_dependencies() sees the
        # experiment it composes as well as the figure's own keys.
        lambda wildcards: hydra_dependencies(
            f"conf/initial_state_estimation/fig_rsw_correlations_{wildcards.pole_model}.yaml",
            overrides=[
                f"dynamics={wildcards.dynamics_model}",
                f"kernels={KERNELS_FOR_DYNAMICS[wildcards.dynamics_model]}",
            ],
        ),
        estimation_output=f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimation_output.tudat",

    output:
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/figures/rsw_correlations/"
        f"initial_state_estimation_rsw_correlations_{{pole_model}}_{{dynamics_model}}.pdf",

    wildcard_constraints:
        pole_model="|".join(POLE_MODELS),
        dynamics_model="|".join(DYNAMICS_MODELS),

    params:
        kernels=lambda wildcards: KERNELS_FOR_DYNAMICS[wildcards.dynamics_model],
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"initial_state_estimation_rsw_correlations_"
            f"{wildcards.pole_model}_{wildcards.dynamics_model}.pdf"
        ),

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/figures/rsw_correlations/rsw_correlations.log",

    shell:
        """
        {PYTHON} scripts/plot_estimation_figure.py \
            --config-name initial_state_estimation/fig_rsw_correlations_{wildcards.pole_model} \
            hydra.run.dir={INITIAL_ESTIMATION_FOLDER}/{wildcards.pole_model}/{wildcards.dynamics_model}/figures/rsw_correlations \
            estimation_output={input.estimation_output} \
            bodies_to_create.Neptune.rotation_model.type={wildcards.pole_model} \
            dynamics={wildcards.dynamics_model} \
            kernels={params.kernels} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule write_parameter_change:
    """Initial vs final parameter table for each pole model's initial state estimate."""

    input:
        python_dependencies("scripts/write_estimation_table.py"),
        hydra_dependencies("conf/initial_state_estimation/write_parameter_change.yaml"),
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() above does not see it.
        "conf/initial_state_estimation/table_parameter_change.yaml",
        estimation_output=f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimation_output.tudat",

    output:
        # The script always writes CSV and Markdown, plus one LaTeX file per
        # style the table config names (booktabs and aa).
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change/parameter_change.csv",
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change/parameter_change.md",
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change/parameter_change_booktabs.tex",
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change/parameter_change_aa.tex",

    wildcard_constraints:
        pole_model="|".join(POLE_MODELS),
        dynamics_model="|".join(DYNAMICS_MODELS),

    params:
        config_name="initial_state_estimation/write_parameter_change",
        folder=f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change",
        table_config="conf/initial_state_estimation/table_parameter_change.yaml",
        output_name="parameter_change",

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change/parameter_change.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            estimation_output={input.estimation_output} \
            output_name={params.output_name} \
            > {log} 2>&1
        """


rule all_initial_state_estimation:
    input:
        f"{INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat",
        f"{INITIAL_ESTIMATION_FOLDER}/prefit_standard_frame.parquet",
        # One fit per pole model and dynamics model
        expand(
            f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimation_output.tudat",
            pole_model=POLE_MODELS,
            dynamics_model=DYNAMICS_MODELS,
        ),
        expand(
            f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimation_log.log",
            pole_model=POLE_MODELS,
            dynamics_model=DYNAMICS_MODELS,
        ),
        # One figure comparing the two pole models, per dynamics model
        expand(
            f"{INITIAL_ESTIMATION_FOLDER}/figures/rsw_initial_state_two_poles/"
            f"initial_state_estimation_rsw_initial_state_two_poles_{{dynamics_model}}.pdf",
            dynamics_model=DYNAMICS_MODELS,
        ),
        # One figure comparing the four dynamics models, per pole model
        expand(
            f"{INITIAL_ESTIMATION_FOLDER}/figures/rsw_initial_state_dynamics_models/"
            f"initial_state_estimation_rsw_initial_state_dynamics_models_{{pole_model}}.pdf",
            pole_model=POLE_MODELS,
        ),
        # One covariance/correlation corner plot per fit
        expand(
            f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/figures/rsw_correlations/"
            f"initial_state_estimation_rsw_correlations_{{pole_model}}_{{dynamics_model}}.pdf",
            pole_model=POLE_MODELS,
            dynamics_model=DYNAMICS_MODELS,
        ),
        # One parameter-change table per fit, in both styles
        expand(
            f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change/"
            f"parameter_change_{{style}}.tex",
            pole_model=POLE_MODELS,
            dynamics_model=DYNAMICS_MODELS,
            style=TABLE_STYLES,
        ),
