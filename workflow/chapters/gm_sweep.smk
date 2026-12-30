""" Gravitational parameter sweep workflow

Ask how well the synthetic observations constrain Neptune's and Triton's
gravitational parameters, and whether estimating one changes the other.

The fits themselves are the ``gravity`` group of the parameter-combination
sweep, see workflow/chapters/parameter_sweeps.smk: a GM set is one row of
``conf/parameter_sweeps/gravity.csv``.  This chapter only adds the analysis that
is specific to the GM question - the parameter-change and goodness-of-fit
tables, and the figures that read the fits against the state-only baseline.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

GM_SWEEP_FOLDER = f"{RESULTS_ROOT}/gm_sweep"

#: The gravity-group specification each GM set corresponds to.  The key is the
#: slug the tables and figure configs use; the value is the ``sweep_spec``
#: wildcard of the fit in the parameter sweep stage.
GM_SETS = {
    "state_plus_neptune_GM": "muN-True_muT-False_j2j4-False",
    "state_plus_triton_GM": "muN-False_muT-True_j2j4-False",
    "state_gm_nep_gm_tri": "muN-True_muT-True_j2j4-False",
}

#: The state-only fit of the same sweep group, used as the baseline every GM
#: fit is read against.  It comes from the gravity group rather than from the
#: initial state estimation stage so that all four fits share one config: the
#: only thing that differs between the curves is which parameters are estimated.
BASELINE_SPEC = "muN-False_muT-False_j2j4-False"

#: Display name per estimated parameter, in parameter-vector order, for each GM
#: set.  TudatPy orders the blocks initial state first, then the scalar
#: parameters in the order the parameter config enables them, so the state names
#: come first and the gravitational parameters follow.  The parameter-change
#: table needs these because its vector is longer than the state-only fit's.
GM_PARAMETER_NAMES = {
    "state_plus_neptune_GM": ["x", "y", "z", "v_x", "v_y", "v_z", "mu_N"],
    "state_plus_triton_GM": ["x", "y", "z", "v_x", "v_y", "v_z", "mu_T"],
    "state_gm_nep_gm_tri": ["x", "y", "z", "v_x", "v_y", "v_z", "mu_N", "mu_T"],
}


def _fit_paths() -> dict[str, str]:
    """Return ``slug -> estimation_output`` for the baseline and every GM fit.

    The baseline is the state-only fit of the same sweep group, so the
    comparison table shows what estimating a GM buys over not estimating one.
    """
    paths = {
        "initial_state": (
            f"{PARAMETER_SWEEP_FOLDER}/gravity/{BASELINE_SPEC}/estimation_output.tudat"
        )
    }
    for slug, spec in GM_SETS.items():
        paths[slug] = f"{PARAMETER_SWEEP_FOLDER}/gravity/{spec}/estimation_output.tudat"
    return paths


rule write_gm_parameter_change:
    """Initial vs final parameter table for each GM-sweep fit.

    The parameter vector is longer than the state-only fit's, so the extra rows
    need naming.  The names come from :data:`GM_PARAMETER_NAMES` rather than the
    table config, because they depend on which parameters the set estimates and
    the rule is the only place that knows the set.
    """

    input:
        python_dependencies("scripts/write_estimation_table.py"),
        hydra_dependencies("conf/gm_sweep/write_gm_parameter_change.yaml"),
        "conf/gm_sweep/table_gm_parameter_change.yaml",
        estimation_output=lambda wildcards: (
            f"{PARAMETER_SWEEP_FOLDER}/gravity/{GM_SETS[wildcards.gm_set]}/estimation_output.tudat"
        ),

    output:
        f"{GM_SWEEP_FOLDER}/{{gm_set}}/tables/gm_parameter_change/gm_parameter_change.csv",
        f"{GM_SWEEP_FOLDER}/{{gm_set}}/tables/gm_parameter_change/gm_parameter_change.md",
        f"{GM_SWEEP_FOLDER}/{{gm_set}}/tables/gm_parameter_change/gm_parameter_change_booktabs.tex",
        f"{GM_SWEEP_FOLDER}/{{gm_set}}/tables/gm_parameter_change/gm_parameter_change_aa.tex",

    wildcard_constraints:
        gm_set="|".join(GM_SETS),

    params:
        config_name="gm_sweep/write_gm_parameter_change",
        folder=f"{GM_SWEEP_FOLDER}/{{gm_set}}/tables/gm_parameter_change",
        table_config="conf/gm_sweep/table_gm_parameter_change.yaml",
        output_name="gm_parameter_change",
        params=lambda wildcards: ",".join(GM_PARAMETER_NAMES[wildcards.gm_set]),

    log:
        f"{GM_SWEEP_FOLDER}/{{gm_set}}/tables/gm_parameter_change/gm_parameter_change.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            estimation_output={input.estimation_output} \
            output_name={params.output_name} \
            "+parameter_names=[{params.params}]" \
            > {log} 2>&1
        """


rule write_gm_goodness_of_fit:
    """Residual RMS and per-RSW-component maximum error for every GM-sweep fit.

    One table comparing all the fits, so the rows are the fits rather than the
    parameters.  The state-only fit of the same sweep group is included as the
    baseline the GM fits are measured against.
    """

    input:
        python_dependencies("scripts/write_estimation_table.py"),
        hydra_dependencies("conf/gm_sweep/write_gm_goodness_of_fit.yaml"),
        "conf/gm_sweep/table_gm_goodness_of_fit.yaml",
        # The sweep's own collection, not the initial state stage's: the fits
        # this table scores were run against it, and reading another chapter's
        # artifact would put that chapter's rules in this one's DAG.
        observations=f"{PARAMETER_SWEEP_COLLECTION_FOLDER}/observations.tudat",
        estimation_outputs=expand(
            f"{PARAMETER_SWEEP_FOLDER}/gravity/{{spec}}/estimation_output.tudat",
            spec=[BASELINE_SPEC, *GM_SETS.values()],
        ),

    output:
        f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit/gm_goodness_of_fit.csv",
        f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit/gm_goodness_of_fit.md",
        f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit/gm_goodness_of_fit_booktabs.tex",
        f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit/gm_goodness_of_fit_aa.tex",

    params:
        config_name="gm_sweep/write_gm_goodness_of_fit",
        folder=f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit",
        table_config="conf/gm_sweep/table_gm_goodness_of_fit.yaml",
        output_name="gm_goodness_of_fit",
        # One ``label=path`` override per fit, in the row order the table shows.
        # The baseline fit comes first so every GM fit is read against it.
        outputs=[f"+estimation_outputs.{slug}={path}" for slug, path in _fit_paths().items()],

    log:
        f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit/gm_goodness_of_fit.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            observations={input.observations} \
            output_name={params.output_name} \
            {params.outputs} \
            > {log} 2>&1
        """


rule rsw_gm_sweep:
    """RSW separation of every GM-sweep fit, with the state-only fit as baseline.

    The reference is the SPICE ephemeris, so each curve is how far that fit's
    propagated Triton departs from SPICE.  Overlaying the state-only fit shows
    whether estimating a GM improves the trajectory or trades one error for
    another.
    """

    input:
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/gm_sweep/fig_rsw_gm_sweep.yaml"),
        simulation_result=f"{PARAMETER_SWEEP_FOLDER}/gravity/{BASELINE_SPEC}/final_iteration_simulation_results.tudat",
        simulation_results=expand(
            f"{PARAMETER_SWEEP_FOLDER}/gravity/{{spec}}/final_iteration_simulation_results.tudat",
            spec=list(GM_SETS.values()),
        ),

    output:
        f"{GM_SWEEP_FOLDER}/figures/rsw_gm_sweep/gm_sweep_rsw_gm_sweep.pdf",

    params:
        results=",".join(
            f"{PARAMETER_SWEEP_FOLDER}/gravity/{spec}/final_iteration_simulation_results.tudat"
            for spec in [BASELINE_SPEC, *GM_SETS.values()]
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="gm_sweep_rsw_gm_sweep.pdf",

    log:
        f"{GM_SWEEP_FOLDER}/figures/rsw_gm_sweep/rsw_gm_sweep.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name gm_sweep/fig_rsw_gm_sweep \
            hydra.run.dir={GM_SWEEP_FOLDER}/figures/rsw_gm_sweep \
            simulation_result={input.simulation_result} \
            +simulation_results=[{params.results}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule rsw_correlations_gm_sweep:
    """RSW covariance/correlation corner plot for each GM-sweep fit.

    The plotter rotates the covariance into the RSW frame, so it rebuilds the
    system of bodies.  The figure config composes the initial state estimation
    config, so the frame is the one the fit used.
    """

    input:
        python_dependencies("scripts/plot_estimation_figure.py"),
        # The figure config is the root config, so hydra_dependencies() sees the
        # experiment it composes as well as the figure's own keys.
        lambda wildcards: hydra_dependencies(
            f"conf/gm_sweep/fig_rsw_correlations_gm_sweep_{wildcards.gm_set}.yaml"
        ),
        estimation_output=lambda wildcards: (
            f"{PARAMETER_SWEEP_FOLDER}/gravity/{GM_SETS[wildcards.gm_set]}/estimation_output.tudat"
        ),

    output:
        f"{GM_SWEEP_FOLDER}/figures/rsw_correlations_gm_sweep_{{gm_set}}/"
        f"gm_sweep_rsw_correlations_{{gm_set}}.pdf",

    wildcard_constraints:
        gm_set="|".join(GM_SETS),

    params:
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"gm_sweep_rsw_correlations_{wildcards.gm_set}.pdf"
        ),

    log:
        f"{GM_SWEEP_FOLDER}/figures/rsw_correlations_gm_sweep_{{gm_set}}/rsw_correlations.log",

    shell:
        """
        {PYTHON} scripts/plot_estimation_figure.py \
            --config-name gm_sweep/fig_rsw_correlations_gm_sweep_{wildcards.gm_set} \
            hydra.run.dir={GM_SWEEP_FOLDER}/figures/rsw_correlations_gm_sweep_{wildcards.gm_set} \
            estimation_output={input.estimation_output} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule all_gm_sweep:
    """The GM investigation's tables and figures."""

    input:
        # One parameter-change table per GM fit, in both styles
        expand(
            f"{GM_SWEEP_FOLDER}/{{gm_set}}/tables/gm_parameter_change/"
            f"gm_parameter_change_{{style}}.tex",
            gm_set=list(GM_SETS),
            style=TABLE_STYLES,
        ),
        # One goodness-of-fit table comparing every fit
        expand(
            f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit/gm_goodness_of_fit_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        # RSW separation of every fit, and one corner plot each
        f"{GM_SWEEP_FOLDER}/figures/rsw_gm_sweep/gm_sweep_rsw_gm_sweep.pdf",
        expand(
            f"{GM_SWEEP_FOLDER}/figures/rsw_correlations_gm_sweep_{{gm_set}}/"
            f"gm_sweep_rsw_correlations_{{gm_set}}.pdf",
            gm_set=list(GM_SETS),
        ),
