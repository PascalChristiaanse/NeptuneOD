""" Parameter-combination sweeps workflow

Fit the Triton initial state once per combination of estimated parameters, and
compare the fits within each sweep group.

The chapter owns its observation collection.  It fits the same synthetic
observations the initial state estimation stage fits, but it builds them itself
rather than consuming that stage's artifacts: a shared artifact made every sweep
fit depend on a rule in another chapter, so re-running the initial state
collection invalidated the whole sweep for no reason.  The collection config
composes the same dataset, dynamics and kernel groups, so the observations are
identical without the two stages sharing a rule.
"""

import json

import pandas as pd

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

#: Estimation config per sweep group.  Each group has its own file so that
#: tuning one group's regularization never invalidates the other group's fits:
#: the config is a declared input of ``estimate_parameter_sweep``, so a shared
#: file would make every edit re-run both groups.
SWEEP_ESTIMATION_CONFIGS = {
    "gravity": "parameter_sweeps/estimation_sweep_gravity",
    "pole": "parameter_sweeps/estimation_sweep_pole",
}


rule generate_parameter_sweep_observations:
    """Build the synthetic observation collection every sweep fit consumes.

    The collection is the sweep's own, so the fits depend on a rule in this
    chapter rather than on the initial state estimation stage.  The config
    composes the same dataset, dynamics and kernel groups that stage uses, so
    the observations are the same ones without the cross-chapter dependency.
    """

    input:
        python_dependencies("scripts/generate_observation_collection.py"),
        hydra_dependencies("conf/parameter_sweeps/coll_synthetic.yaml"),

    output:
        f"{PARAMETER_SWEEP_COLLECTION_FOLDER}/observations.tudat",
        f"{PARAMETER_SWEEP_COLLECTION_FOLDER}/standard_frame.parquet",

    params:
        config_name="parameter_sweeps/coll_synthetic",
        folder=PARAMETER_SWEEP_COLLECTION_FOLDER,

    log:
        f"{PARAMETER_SWEEP_FOLDER}/generate_observations.log",

    shell:
        """
        {PYTHON} scripts/generate_observation_collection.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            > {log} 2>&1
        """


rule estimate_parameter_sweep:
    """Fit the Triton initial state for one parameter-combination specification.

    The specification is the only thing that varies.  Dynamics, kernels, epochs
    and dependent variables come from the sweep's own estimation config, which
    composes the same groups the initial state estimation config does, so a
    sweep fit differs from the state-only fit in exactly one thing: which
    parameters are estimated.  Initial values come from the force and rotation
    models (SPICE and the configured gravity field) unless the specification
    gives a ``value``.

    The solver log is an output, not just a log: the analysis reads it to decide
    whether the fit converged, because the estimator reports that only in its
    own log.

    A fit can also *diverge*: when the estimated parameters are not separately
    observable the normal matrix is singular, the least-squares step explodes,
    and the resulting parameters cannot be propagated.  That is a property of
    the parameter set, not a failure of the pipeline, so the stage records it in
    ``estimation_diverged.json`` and writes no artifacts.  The two artifact
    outputs are therefore ``touch()``-ed: Snakemake requires every declared
    output to exist, and ``touch()`` creates an empty placeholder only when the
    script did not write the file itself.  Consumers check for the sidecar
    before loading, so a placeholder is never mistaken for a fit.
    """

    input:
        python_dependencies("scripts/solve_estimation.py"),
        # The config is per sweep group, so the dependency is resolved from the
        # wildcard: editing the gravity config must not re-run the pole fits.
        lambda wildcards: hydra_dependencies(
            f"conf/{SWEEP_ESTIMATION_CONFIGS[wildcards.sweep_group]}.yaml"
        ),
        f"{PARAMETER_SWEEP_COLLECTION_FOLDER}/observations.tudat",
        f"{PARAMETER_SWEEP_COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        touch(
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_output.tudat"
        ),
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_log.log",
        # The best iteration's propagated trajectory.  The RSW figures decompose
        # its dependent variables, so it is an output rather than a side effect.
        touch(
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/final_iteration_simulation_results.tudat"
        ),

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),
        sweep_spec=r"[A-Za-z0-9_-]+",

    params:
        # Resolved here rather than in the shell, which only knows wildcards.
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
        config_name=lambda wildcards: SWEEP_ESTIMATION_CONFIGS[wildcards.sweep_group],
        folder=PARAMETER_SWEEP_FOLDER,
        observations=f"{PARAMETER_SWEEP_COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{PARAMETER_SWEEP_COLLECTION_FOLDER}/standard_frame.parquet",

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimate.log",

    shell:
        """
        {PYTHON} scripts/solve_estimation.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder}/{wildcards.sweep_group}/{wildcards.sweep_spec} \
            observations={params.observations} \
            standard_frame={params.standard_frame} \
            '{params.override}' \
            > {log} 2>&1
        """


rule analyse_parameter_sweep:
    """Compare every fit of one sweep group in a single table.

    The table lists every specification of the group, in truth-table order,
    with the convergence verdict read from each fit's solver log and the
    residual RMS of its best iteration.  A specification whose fit produced no
    output is still listed, as not converged, so a missing fit is visible rather
    than absent.
    """

    input:
        python_dependencies("scripts/analyse_parameter_sweep.py"),
        hydra_dependencies("conf/parameter_sweeps/analyse_parameter_sweep.yaml"),
        "conf/parameter_sweeps/table_sweep_comparison.yaml",
        lambda wildcards: f"conf/parameter_sweeps/{wildcards.sweep_group}.csv",
        estimation_outputs=lambda wildcards: expand(
            f"{PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{{sweep_spec}}/estimation_output.tudat",
            sweep_spec=list(SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns),
        ),
        estimation_logs=lambda wildcards: expand(
            f"{PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{{sweep_spec}}/estimation_log.log",
            sweep_spec=list(SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns),
        ),

    output:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
        f"{{sweep_group}}_sweep_comparison.csv",
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
        f"{{sweep_group}}_sweep_comparison.md",
        # One LaTeX file per style.  The style is expanded here rather than
        # left as a wildcard: the rule's wildcard is the group, and a second
        # wildcard in the output would have to be filled by the caller.
        [
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
            f"{{sweep_group}}_sweep_comparison_{style}.tex"
            for style in TABLE_STYLES
        ],

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),

    params:
        # Everything the shell needs is a param, so the toy pipeline can reuse
        # this rule with ``use rule ... as ... with:`` instead of duplicating it.
        folder=lambda wildcards: (
            f"{PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/tables/sweep_comparison"
        ),
        table_config="conf/parameter_sweeps/table_sweep_comparison.yaml",
        sweep_csv=lambda wildcards: f"conf/parameter_sweeps/{wildcards.sweep_group}.csv",

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/analyse.log",

    shell:
        """
        {PYTHON} scripts/analyse_parameter_sweep.py \
            hydra.run.dir={params.folder} \
            sweep_group={wildcards.sweep_group} \
            sweep_dir={PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group} \
            table_config={params.table_config} \
            sweep_csv={params.sweep_csv} \
            output_name={wildcards.sweep_group}_sweep_comparison \
            > {log} 2>&1
        """


rule plot_parameter_sweep:
    """Draw the specification curve of one sweep group.

    The figure is the truth table and the residual RMS of the same fits, aligned
    row by row and sorted by RMS.  It reads the comparison table rather than the
    estimation outputs, so the figure and the table cannot disagree about what a
    fit did.  Fits that did not converge are kept and marked.
    """

    input:
        python_dependencies("scripts/plot_sweep_figure.py"),
        lambda wildcards: hydra_dependencies(
            f"conf/parameter_sweeps/fig_specification_curve_{wildcards.sweep_group}.yaml"
        ),
        sweep_table=f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
        f"{{sweep_group}}_sweep_comparison.csv",

    output:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/specification_curve/"
        f"parameter_sweeps_specification_curve_{{sweep_group}}.pdf",

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),

    params:
        # Everything the shell needs is a param, so the toy pipeline can reuse
        # this rule with ``use rule ... as ... with:`` instead of duplicating it.
        folder=PARAMETER_SWEEP_FOLDER,
        config_name=lambda wildcards: (
            f"parameter_sweeps/fig_specification_curve_{wildcards.sweep_group}"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"parameter_sweeps_specification_curve_{wildcards.sweep_group}.pdf"
        ),

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/specification_curve/specification_curve.log",

    shell:
        """
        {PYTHON} scripts/plot_sweep_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder}/{wildcards.sweep_group}/figures/specification_curve \
            sweep_table={input.sweep_table} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule rsw_correlations_parameter_sweep:
    """RSW covariance/correlation corner plot for each fit of a sweep group.

    The plotter rotates the covariance into the RSW frame, so it rebuilds the
    system of bodies.  The stage config composes the initial state estimation
    config, so the frame is the one the fit used.

    Every specification estimates a different parameter set, so the figure
    config carries no ``parameter_names``.  The plotter labels the six Cartesian
    elements itself and the plotting script names the remaining blocks from the
    fit: it rebuilds each fit's parameter set from the ``config.yaml`` saved
    beside its ``estimation_output.tudat``, so the labels describe the parameters
    that fit actually estimated.  A static list would be wrong for most of the
    fits in a group.
    """

    input:
        python_dependencies("scripts/plot_estimation_figure.py"),
        # The figure config is the root config, so hydra_dependencies() sees the
        # experiment it composes as well as the figure's own keys.
        lambda wildcards: hydra_dependencies(
            f"conf/parameter_sweeps/fig_rsw_correlations_sweep_{wildcards.sweep_group}.yaml"
        ),
        estimation_output=(
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_output.tudat"
        ),

    output:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/figures/rsw_correlations/"
        f"parameter_sweeps_rsw_correlations_{{sweep_group}}_{{sweep_spec}}.pdf",

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),
        sweep_spec=r"[A-Za-z0-9_-]+",

    params:
        # Everything the shell needs is a param, so the toy pipeline can reuse
        # this rule with ``use rule ... as ... with:`` instead of duplicating it.
        folder=PARAMETER_SWEEP_FOLDER,
        config_name=lambda wildcards: (
            f"parameter_sweeps/fig_rsw_correlations_sweep_{wildcards.sweep_group}"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"parameter_sweeps_rsw_correlations_"
            f"{wildcards.sweep_group}_{wildcards.sweep_spec}.pdf"
        ),

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/figures/rsw_correlations/rsw_correlations.log",

    shell:
        """
        {PYTHON} scripts/plot_estimation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder}/{wildcards.sweep_group}/{wildcards.sweep_spec}/figures/rsw_correlations \
            estimation_output={input.estimation_output} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule rsw_parameter_sweep:
    """RSW separation of every fit of one sweep group, overlaid on one figure.

    The dependent variable is ``relative_position(Triton Spice, Triton)``, so
    each curve is how far that specification's propagated Triton departs from
    the nep097 SPICE ephemeris.  Overlaying the group shows whether estimating a
    parameter improves the trajectory or trades one error for another.

    The legend labels are derived from the group's sweep CSV, in the order the
    results are passed, so the rule stays free of model names.
    """

    input:
        python_dependencies("scripts/plot_simulation_figure.py"),
        # The figure config is the root config, so hydra_dependencies() sees the
        # experiment it composes as well as the figure's own keys.
        lambda wildcards: hydra_dependencies(
            f"conf/parameter_sweeps/fig_rsw_sweep_{wildcards.sweep_group}.yaml"
        ),
        lambda wildcards: f"conf/parameter_sweeps/{wildcards.sweep_group}.csv",
        simulation_results=lambda wildcards: expand(
            f"{PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{{sweep_spec}}/final_iteration_simulation_results.tudat",
            sweep_spec=list(SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns),
        ),

    output:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/rsw_sweep/"
        f"parameter_sweeps_rsw_sweep_{{sweep_group}}.pdf",

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),

    params:
        folder=PARAMETER_SWEEP_FOLDER,
        config_name=lambda wildcards: (
            f"parameter_sweeps/fig_rsw_sweep_{wildcards.sweep_group}"
        ),
        results=lambda wildcards: ",".join(
            f"{PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{spec}/final_iteration_simulation_results.tudat"
            for spec in SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns
        ),
        # One label per specification, in the order the results are passed.  A
        # specification that enables nothing is the state-only baseline.
        labels=lambda wildcards: json.dumps(
            [
                " + ".join(key for key, enabled in row.items() if enabled) or "state only"
                for row in pd.read_csv(
                    f"conf/parameter_sweeps/{wildcards.sweep_group}.csv"
                ).to_dict("records")
            ]
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"parameter_sweeps_rsw_sweep_{wildcards.sweep_group}.pdf"
        ),

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/rsw_sweep/rsw_sweep.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder}/{wildcards.sweep_group}/figures/rsw_sweep \
            +simulation_results=[{params.results}] \
            '+labels={params.labels}' \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule rsw_parameter_sweep_fit:
    """RSW separation of one sweep fit, on its own figure.

    The same dependent variable as :rule:`rsw_parameter_sweep`, but decomposed
    for a single specification.  The group overlay answers "which combination is
    closest to nep097?"; this answers "how is this one wrong?".
    """

    input:
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/parameter_sweeps/fig_rsw_sweep_fit.yaml"),
        simulation_result=(
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/final_iteration_simulation_results.tudat"
        ),

    output:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/figures/rsw_sweep/"
        f"parameter_sweeps_rsw_sweep_{{sweep_group}}_{{sweep_spec}}.pdf",

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),
        sweep_spec=r"[A-Za-z0-9_-]+",

    params:
        folder=PARAMETER_SWEEP_FOLDER,
        config_name="parameter_sweeps/fig_rsw_sweep_fit",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"parameter_sweeps_rsw_sweep_{wildcards.sweep_group}_{wildcards.sweep_spec}.pdf"
        ),

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/figures/rsw_sweep/rsw_sweep.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder}/{wildcards.sweep_group}/{wildcards.sweep_spec}/figures/rsw_sweep \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule parameter_history_parameter_sweep:
    """Parameter update history of every fit of one sweep group, one panel per parameter.

    A grid of panels, one per parameter, with one curve per estimation inside each
    panel.  A fit that does not estimate a parameter has no curve in that panel,
    and a parameter no fit estimates gets no panel at all - which is what makes
    the group readable: a single axes let one exploding parameter set the scale
    for every other curve.

    The fits estimate different parameter sets, so the rule passes the enabled
    keys of each fit alongside its results.  The figure config maps those keys to
    parameter names, in parameter-vector order (TudatPy puts the initial state
    first, then the scalars, then the vectors), so the panels are named and
    ordered without the rule knowing any model names.

    The labels are derived from the group's sweep CSV, in the order the results
    are passed, so the rule stays free of model names.
    """

    input:
        python_dependencies("scripts/plot_estimation_figure.py"),
        lambda wildcards: hydra_dependencies(
            f"conf/parameter_sweeps/fig_parameter_history_{wildcards.sweep_group}.yaml"
        ),
        lambda wildcards: f"conf/parameter_sweeps/{wildcards.sweep_group}.csv",
        estimation_outputs=lambda wildcards: expand(
            f"{PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{{sweep_spec}}/estimation_output.tudat",
            sweep_spec=list(SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns),
        ),

    output:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/parameter_history/"
        f"parameter_sweeps_parameter_history_{{sweep_group}}.pdf",

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),

    params:
        # Everything the shell needs is a param, so the toy pipeline can reuse
        # this rule with ``use rule ... as ... with:`` instead of duplicating it.
        folder=PARAMETER_SWEEP_FOLDER,
        config_name=lambda wildcards: (
            f"parameter_sweeps/fig_parameter_history_{wildcards.sweep_group}"
        ),
        results=lambda wildcards: ",".join(
            f"{PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{spec}/estimation_output.tudat"
            for spec in SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns
        ),
        # One label per specification, in the order the results are passed.  A
        # specification that enables nothing is the state-only baseline.
        labels=lambda wildcards: json.dumps(
            [
                " + ".join(key for key, enabled in row.items() if enabled) or "state only"
                for row in pd.read_csv(
                    f"conf/parameter_sweeps/{wildcards.sweep_group}.csv"
                ).to_dict("records")
            ]
        ),
        # The enabled keys of each fit, in the same order, so the plotter can name
        # its rows from the figure config's ``parameter_blocks``.  The initial
        # state is always estimated, so it is added here rather than repeated in
        # every row of the truth table.
        parameter_sets=lambda wildcards: json.dumps(
            [
                ["initial_state", *(key for key, enabled in row.items() if enabled)]
                for row in pd.read_csv(
                    f"conf/parameter_sweeps/{wildcards.sweep_group}.csv"
                ).to_dict("records")
            ]
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"parameter_sweeps_parameter_history_{wildcards.sweep_group}.pdf"
        ),

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/parameter_history/parameter_history.log",

    shell:
        """
        {PYTHON} scripts/plot_estimation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder}/{wildcards.sweep_group}/figures/parameter_history \
            +estimation_outputs=[{params.results}] \
            '+labels={params.labels}' \
            '+parameter_sets={params.parameter_sets}' \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule all_parameter_sweeps:
    """Every fit of both sweep groups, with their tables and figures."""

    input:
        # The collection every fit consumes.  It is this chapter's own, so the
        # sweep's DAG contains no rule from another chapter.
        f"{PARAMETER_SWEEP_COLLECTION_FOLDER}/observations.tudat",
        # Every parameter combination of both sweep groups, the comparison table
        # per group, and the specification curve per group.  The specifications
        # are expanded per group, because each group has its own list; a single
        # expand() cannot vary two wildcards together.
        [
            f"{PARAMETER_SWEEP_FOLDER}/{group}/{index}/estimation_output.tudat"
            for group in SWEEP_GROUPS
            for index in SWEEP_PARAMSPACES[group].instance_patterns
        ],
        expand(
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
            f"{{sweep_group}}_sweep_comparison_{{style}}.tex",
            sweep_group=SWEEP_GROUPS,
            style=TABLE_STYLES,
        ),
        expand(
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/specification_curve/"
            f"parameter_sweeps_specification_curve_{{sweep_group}}.pdf",
            sweep_group=SWEEP_GROUPS,
        ),
        # One RSW corner plot and one RSW separation figure per fit, plus one
        # RSW overlay per group.
        [
            f"{PARAMETER_SWEEP_FOLDER}/{group}/{index}/figures/rsw_correlations/"
            f"parameter_sweeps_rsw_correlations_{group}_{index}.pdf"
            for group in SWEEP_GROUPS
            for index in SWEEP_PARAMSPACES[group].instance_patterns
        ],
        [
            f"{PARAMETER_SWEEP_FOLDER}/{group}/{index}/figures/rsw_sweep/"
            f"parameter_sweeps_rsw_sweep_{group}_{index}.pdf"
            for group in SWEEP_GROUPS
            for index in SWEEP_PARAMSPACES[group].instance_patterns
        ],
        expand(
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/rsw_sweep/"
            f"parameter_sweeps_rsw_sweep_{{sweep_group}}.pdf",
            sweep_group=SWEEP_GROUPS,
        ),
        expand(
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/parameter_history/"
            f"parameter_sweeps_parameter_history_{{sweep_group}}.pdf",
            sweep_group=SWEEP_GROUPS,
        ),
