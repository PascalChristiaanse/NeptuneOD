""" Final ephemeris workflow

Derive the final Triton ephemeris of the thesis.

The chapter fits the Wang et al. (2023) dynamical model to every Triton
observation the pipeline holds - the NSDB ground-based astrometry, the Voyager 2
flyby and the Gaia archive - and reports the solution.

It produces:

Solver
    ``solver_rms``
        Residual RMS per iteration, which is how the convergence is read.
Orbit
    ``rsw_difference``
        The fitted trajectory minus NEP097, decomposed into the RSW frame.
    ``covariance_correlations``
        The covariance and correlation of the ten estimated parameters.
    ``propagated_formal_errors.npz``
        The fitted covariance propagated over the fitted arc, reduced to the
        Cartesian and RSW formal errors and the RSW difference.  The formal-error
        figures read this archive.
    ``formal_errors_rsw``
        The propagated 1-sigma formal errors in the radial, along-track and
        cross-track directions.
Table
    ``final_ephemeris_parameters``
        A priori vs final value, absolute and relative change, formal error and
        the shift in units of that formal error.
Post-fit residuals
    ``postfit_radec_ground_based``, ``postfit_scatter_ground_based``,
    ``postfit_density_ground_based``, ``postfit_radec_voyager``,
    ``postfit_radec_gaia``, ``postfit_scan_gaia``
        The same six figures the pre-fit chapter draws, but against the fitted
        trajectory instead of NEP097.

To produce those it implements rules to

1. build the observation collection and its standard frame
2. solve the orbit determination problem
3. propagate the fitted covariance over the fitted arc
4. draw the figures and write the table
5. rebuild the three per-source collections and reduce them against the fitted
   trajectory, then draw the post-fit residual figures

The fit itself is one rule: ``solve_estimation.py`` applies the configured
outlier rejection and weighting before it estimates, and saves the
final-iteration trajectory alongside the solution.  That is why this chapter has
no propagation rule and no ``prop_*.yaml``: the post-fit trajectory the figures
need is an artifact of the estimation stage.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

FINAL_EPHEMERIS_FOLDER = f"{RESULTS_ROOT}/final_ephemeris"

#: The collection stage's artifacts.  The fit consumes both: the collection
#: carries the observations, the frame carries the columns the outlier-rejection
#: and weighting engines read.
COLLECTION_FOLDER = f"{FINAL_EPHEMERIS_FOLDER}/observation_collection"

#: The estimation stage's artifacts.
ESTIMATION_FOLDER = f"{FINAL_EPHEMERIS_FOLDER}/estimation"

#: The post-fit residual stage.  Each source is collected and reduced on its own,
#: because the residual plotters draw every row of the collection they are given.
POSTFIT_FOLDER = f"{FINAL_EPHEMERIS_FOLDER}/postfit"

#: The observation sources, each collected and reduced on its own.
SOURCES = [
    "ground_based",
    "voyager",
    "gaia",
]

#: Every figure the chapter draws.
#:
#: Each name is both the ``figures/<name>/`` folder and the output stem, so the
#: rule, the folder and the ``output_file`` of the figure config stay in step.
FIGURES = [
    "solver_rms",
    "rsw_difference",
    "covariance_correlations",
    "formal_errors_rsw",
    "error_ratio",
]

#: Every post-fit residual figure the chapter draws, one per source and plotter.
#:
#: The names mirror the pre-fit chapter's, prefixed with ``postfit_`` so the two
#: sets cannot collide in the results tree.
POSTFIT_FIGURES = [
    "postfit_radec_ground_based",
    "postfit_scatter_ground_based",
    "postfit_density_ground_based",
    "postfit_radec_voyager",
    "postfit_radec_gaia",
    "postfit_scan_gaia",
]


rule generate_final_observation_collection:
    """Build the collection holding every Triton observation the fit consumes."""

    input:
        script=python_dependencies("scripts/generate_observation_collection.py"),
        config=hydra_dependencies("conf/final_ephemeris/coll_final.yaml"),

    output:
        f"{COLLECTION_FOLDER}/observations.tudat",
        f"{COLLECTION_FOLDER}/standard_frame.parquet",

    params:
        config_name="final_ephemeris/coll_final",
        folder=COLLECTION_FOLDER,

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/observation_collection.log",

    shell:
        """
        {PYTHON} scripts/generate_observation_collection.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            > {log} 2>&1
        """


rule estimate_final_ephemeris:
    """Solve the final ephemeris: Wang et al. (2023) against every observation.

    The stage applies the configured outlier rejection and weighting before it
    estimates, so the weights and the rejection report are outputs of this rule
    as much as the solution is.

    ``touch()`` on the solution artifacts because a diverged fit writes no
    artifacts at all - it records the divergence in ``estimation_diverged.json``
    instead and the stage still succeeds.  The figure rules read that sidecar and
    publish a placeholder carrying the reason.
    """

    input:
        script=python_dependencies("scripts/solve_estimation.py"),
        config=hydra_dependencies("conf/final_ephemeris/estimation_final.yaml"),
        observations=f"{COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        touch(f"{ESTIMATION_FOLDER}/estimation_output.tudat"),
        touch(f"{ESTIMATION_FOLDER}/final_iteration_simulation_results.tudat"),
        f"{ESTIMATION_FOLDER}/estimation_log.log",
        f"{ESTIMATION_FOLDER}/observation_weights.csv",
        f"{ESTIMATION_FOLDER}/outlier_rejection_metadata.json",
        f"{ESTIMATION_FOLDER}/filtered_observations.tudat",
        f"{ESTIMATION_FOLDER}/prefit_residuals_observations.tudat",

    params:
        config_name="final_ephemeris/estimation_final",
        folder=ESTIMATION_FOLDER,

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/estimation.log",

    shell:
        """
        {PYTHON} scripts/solve_estimation.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_solver_rms:
    """Residual RMS per iteration of the final fit."""

    input:
        script=python_dependencies("scripts/plot_estimation_figure.py"),
        config=hydra_dependencies("conf/final_ephemeris/fig_solver_rms.yaml"),
        estimation_output=f"{ESTIMATION_FOLDER}/estimation_output.tudat",

    output:
        f"{FINAL_EPHEMERIS_FOLDER}/figures/solver_rms/solver_rms.pdf",
        f"{FINAL_EPHEMERIS_FOLDER}/figures/solver_rms/solver_rms.fig",

    params:
        config_name="final_ephemeris/fig_solver_rms",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/figures/solver_rms",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/plot_solver_rms.log",

    shell:
        """
        {PYTHON} scripts/plot_estimation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            estimation_output={input.estimation_output} \
            > {log} 2>&1
        """


rule plot_rsw_difference:
    """RSW difference of the fitted trajectory with respect to NEP097.

    The figure reads the final-iteration trajectory the estimation stage saved,
    so it needs no propagation rule of its own.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies("conf/final_ephemeris/fig_rsw_difference.yaml"),
        simulation_result=f"{ESTIMATION_FOLDER}/final_iteration_simulation_results.tudat",

    output:
        f"{FINAL_EPHEMERIS_FOLDER}/figures/rsw_difference/rsw_difference.pdf",
        f"{FINAL_EPHEMERIS_FOLDER}/figures/rsw_difference/rsw_difference.fig",

    params:
        config_name="final_ephemeris/fig_rsw_difference",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/figures/rsw_difference",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/plot_rsw_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            simulation_result={input.simulation_result} \
            > {log} 2>&1
        """


rule plot_covariance_correlations:
    """Covariance and correlation of the ten estimated parameters.

    The plotter rotates the covariance into the RSW frame, so it rebuilds the
    system of bodies.  The figure config composes the estimation config, so the
    environment is the one the fit used.
    """

    input:
        script=python_dependencies("scripts/plot_estimation_figure.py"),
        # The figure config is the root config, so hydra_dependencies() sees the
        # experiment it composes as well as the figure's own keys.
        config=hydra_dependencies("conf/final_ephemeris/fig_covariance_correlations.yaml"),
        estimation_output=f"{ESTIMATION_FOLDER}/estimation_output.tudat",

    output:
        f"{FINAL_EPHEMERIS_FOLDER}/figures/covariance_correlations/covariance_correlations.pdf",
        f"{FINAL_EPHEMERIS_FOLDER}/figures/covariance_correlations/covariance_correlations.fig",

    params:
        config_name="final_ephemeris/fig_covariance_correlations",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/figures/covariance_correlations",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/plot_covariance_correlations.log",

    shell:
        """
        {PYTHON} scripts/plot_estimation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            estimation_output={input.estimation_output} \
            > {log} 2>&1
        """


rule propagate_final_covariance:
    """Propagate the fitted covariance over the arc the fit was run on.

    The stage rebuilds the state transition interface from the variational
    results the estimation output carries, so it runs in a fresh process and does
    not need the estimator that produced the fit.

    The archive it writes is what the formal-error figures read: the Cartesian
    and RSW 1-sigma curves, and the RSW difference with its uncertainty
    envelopes.
    """

    input:
        script=python_dependencies("scripts/propagate_covariance.py"),
        config=hydra_dependencies("conf/propagate_covariance.yaml"),
        estimation_output=f"{ESTIMATION_FOLDER}/estimation_output.tudat",
        simulation_result=f"{ESTIMATION_FOLDER}/final_iteration_simulation_results.tudat",

    output:
        f"{ESTIMATION_FOLDER}/propagated_formal_errors.npz",

    params:
        folder=ESTIMATION_FOLDER,

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/propagate_covariance.log",

    shell:
        """
        {PYTHON} scripts/propagate_covariance.py \
            hydra.run.dir={params.folder} \
            estimation_output={input.estimation_output} \
            simulation_result={input.simulation_result} \
            > {log} 2>&1
        """


rule plot_formal_errors_rsw:
    """Propagated 1-sigma formal errors of the fitted trajectory, in the RSW frame.

    The figure reads the archive ``propagate_final_covariance`` writes, so it
    needs no simulation result of its own.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies("conf/final_ephemeris/fig_formal_errors_rsw.yaml"),
        formal_errors=f"{ESTIMATION_FOLDER}/propagated_formal_errors.npz",

    output:
        f"{FINAL_EPHEMERIS_FOLDER}/figures/formal_errors_rsw/formal_errors_rsw.pdf",
        f"{FINAL_EPHEMERIS_FOLDER}/figures/formal_errors_rsw/formal_errors_rsw.fig",

    params:
        config_name="final_ephemeris/fig_formal_errors_rsw",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/figures/formal_errors_rsw",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/plot_formal_errors_rsw.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            formal_errors={input.formal_errors} \
            > {log} 2>&1
        """


rule plot_error_ratio:
    """True-to-formal error ratio of the fitted trajectory, in the RSW frame.

    The true error is the fitted trajectory minus NEP097; the formal error is the
    propagated 1-sigma uncertainty.  Both are read from the archive
    ``propagate_final_covariance`` writes, so this rule needs no simulation
    result of its own.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies("conf/final_ephemeris/fig_error_ratio.yaml"),
        formal_errors=f"{ESTIMATION_FOLDER}/propagated_formal_errors.npz",

    output:
        f"{FINAL_EPHEMERIS_FOLDER}/figures/error_ratio/error_ratio.pdf",
        f"{FINAL_EPHEMERIS_FOLDER}/figures/error_ratio/error_ratio.fig",

    params:
        config_name="final_ephemeris/fig_error_ratio",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/figures/error_ratio",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/plot_error_ratio.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            formal_errors={input.formal_errors} \
            > {log} 2>&1
        """


rule write_outlier_rejection_table:
    """Observations rejected per observation set, as an A&A table.

    The counts come from the complementary pair the estimation stage writes: the
    collection saved with its pre-fit residuals (every row present, so it
    supplies the total) and the post-rejection collection (diffing the two marks
    the rejected rows).  This is the same diff the outlier-rejection figure uses.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/tables/outlier_rejection_summary.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/write_estimation_table.yaml"),
        observations=f"{ESTIMATION_FOLDER}/prefit_residuals_observations.tudat",
        filtered_observations=f"{ESTIMATION_FOLDER}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix; only
        # a multi-style config produces ``<name>_<style>.tex``.
        f"{FINAL_EPHEMERIS_FOLDER}/tables/outlier_rejection_summary.tex",

    params:
        folder=f"{FINAL_EPHEMERIS_FOLDER}/tables",
        table_config="conf/tables/outlier_rejection_summary.yaml",
        output_name="outlier_rejection_summary",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/write_outlier_rejection_table.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            observations={input.observations} \
            filtered_observations={input.filtered_observations} \
            standard_frame={input.standard_frame} \
            output_name={params.output_name} \
            > {log} 2>&1
        """


rule write_parameter_table:
    """A priori vs final parameter values of the final ephemeris."""

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/tables/final_ephemeris_parameters.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/write_estimation_table.yaml"),
        estimation_output=f"{ESTIMATION_FOLDER}/estimation_output.tudat",

    output:
        # One LaTeX file per style the table config names (booktabs and aa).
        f"{FINAL_EPHEMERIS_FOLDER}/tables/final_ephemeris_parameters_booktabs.tex",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/final_ephemeris_parameters_aa.tex",

    params:
        folder=f"{FINAL_EPHEMERIS_FOLDER}/tables",
        table_config="conf/tables/final_ephemeris_parameters.yaml",
        output_name="final_ephemeris_parameters",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/write_parameter_table.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            estimation_output={input.estimation_output} \
            output_name={params.output_name} \
            > {log} 2>&1
        """


rule generate_postfit_observations:
    """Build the observation collection of one source, for the post-fit residuals.

    The three sources are collected separately because the residual plotters draw
    every row of the collection they are given: the ground-based figure must not
    show Voyager 2 or Gaia, and the two Gaia figures must show nothing else.
    """

    input:
        script=python_dependencies("scripts/generate_observation_collection.py"),
        config=lambda wildcards: hydra_dependencies(
            f"conf/final_ephemeris/coll_postfit_{wildcards.source}.yaml"
        ),

    output:
        f"{POSTFIT_FOLDER}/{{source}}/observations.tudat",
        f"{POSTFIT_FOLDER}/{{source}}/standard_frame.parquet",

    wildcard_constraints:
        source="|".join(SOURCES),

    params:
        config_name=lambda wildcards: f"final_ephemeris/coll_postfit_{wildcards.source}",
        folder=lambda wildcards: f"{POSTFIT_FOLDER}/{wildcards.source}",

    log:
        f"{POSTFIT_FOLDER}/{{source}}/observation_collection.log",

    shell:
        """
        {PYTHON} scripts/generate_observation_collection.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            > {log} 2>&1
        """


rule calc_postfit_residuals:
    """Compute the residuals of one source against the fitted trajectory.

    ``observation_source.type: propagation`` installs the saved final-iteration
    trajectory as Triton's ephemeris, so the residuals are post-fit.
    """

    input:
        observations=f"{POSTFIT_FOLDER}/{{source}}/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/{{source}}/standard_frame.parquet",
        script=python_dependencies("scripts/prefit_residuals.py"),
        config=lambda wildcards: hydra_dependencies(
            f"conf/final_ephemeris/calc_postfit_{wildcards.source}.yaml"
        ),
        propagation_result=f"{ESTIMATION_FOLDER}/final_iteration_simulation_results.tudat",

    output:
        f"{POSTFIT_FOLDER}/{{source}}/residuals/observations.tudat",
        f"{POSTFIT_FOLDER}/{{source}}/residuals/standard_frame.parquet",
        f"{POSTFIT_FOLDER}/{{source}}/residuals/observation_source.json",

    wildcard_constraints:
        source="|".join(SOURCES),

    params:
        config_name=lambda wildcards: f"final_ephemeris/calc_postfit_{wildcards.source}",
        folder=lambda wildcards: f"{POSTFIT_FOLDER}/{wildcards.source}/residuals",

    log:
        f"{POSTFIT_FOLDER}/{{source}}/calc_postfit_residuals.log",

    shell:
        """
        {PYTHON} scripts/prefit_residuals.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            observation_source.propagation_result={input.propagation_result} \
            > {log} 2>&1
        """


rule plot_postfit_radec_ground_based:
    """RA/Dec post-fit residuals of the ground-based astrometry, per observatory."""

    input:
        observations=f"{POSTFIT_FOLDER}/ground_based/residuals/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/ground_based/residuals/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/final_ephemeris/fig_postfit_radec_ground_based.yaml"),

    output:
        f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based/postfit_radec_ground_based.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based/postfit_radec_ground_based.fig",

    params:
        config_name="final_ephemeris/fig_postfit_radec_ground_based",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_radec_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_postfit_scatter_ground_based:
    """RA/Dec post-fit residual scatter of the ground-based astrometry."""

    input:
        observations=f"{POSTFIT_FOLDER}/ground_based/residuals/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/ground_based/residuals/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/final_ephemeris/fig_postfit_scatter_ground_based.yaml"),

    output:
        f"{POSTFIT_FOLDER}/figures/postfit_scatter_ground_based/postfit_scatter_ground_based.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_scatter_ground_based/postfit_scatter_ground_based.fig",

    params:
        config_name="final_ephemeris/fig_postfit_scatter_ground_based",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_scatter_ground_based",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_scatter_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_postfit_density_ground_based:
    """RA/Dec post-fit residual density of the ground-based astrometry."""

    input:
        observations=f"{POSTFIT_FOLDER}/ground_based/residuals/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/ground_based/residuals/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/final_ephemeris/fig_postfit_density_ground_based.yaml"),

    output:
        f"{POSTFIT_FOLDER}/figures/postfit_density_ground_based/postfit_density_ground_based.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_density_ground_based/postfit_density_ground_based.fig",

    params:
        config_name="final_ephemeris/fig_postfit_density_ground_based",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_density_ground_based",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_density_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_postfit_radec_voyager:
    """RA/Dec post-fit residuals of the Voyager 2 astrometry."""

    input:
        observations=f"{POSTFIT_FOLDER}/voyager/residuals/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/voyager/residuals/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/final_ephemeris/fig_postfit_radec_voyager.yaml"),

    output:
        f"{POSTFIT_FOLDER}/figures/postfit_radec_voyager/postfit_radec_voyager.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_radec_voyager/postfit_radec_voyager.fig",

    params:
        config_name="final_ephemeris/fig_postfit_radec_voyager",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_radec_voyager",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_radec_voyager.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_postfit_radec_gaia:
    """RA/Dec post-fit residuals of the Gaia astrometry, as a scatter in epoch."""

    input:
        observations=f"{POSTFIT_FOLDER}/gaia/residuals/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/gaia/residuals/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/final_ephemeris/fig_postfit_radec_gaia.yaml"),

    output:
        f"{POSTFIT_FOLDER}/figures/postfit_radec_gaia/postfit_radec_gaia.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_radec_gaia/postfit_radec_gaia.fig",

    params:
        config_name="final_ephemeris/fig_postfit_radec_gaia",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_radec_gaia",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_radec_gaia.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_postfit_scan_gaia:
    """Scan-frame post-fit residuals of the Gaia astrometry."""

    input:
        observations=f"{POSTFIT_FOLDER}/gaia/residuals/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/gaia/residuals/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/final_ephemeris/fig_postfit_scan_gaia.yaml"),

    output:
        f"{POSTFIT_FOLDER}/figures/postfit_scan_gaia/postfit_scan_gaia.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_scan_gaia/postfit_scan_gaia.fig",

    params:
        config_name="final_ephemeris/fig_postfit_scan_gaia",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_scan_gaia",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_scan_gaia.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule all_final_ephemeris:
    input:
        f"{ESTIMATION_FOLDER}/estimation_log.log",
        f"{ESTIMATION_FOLDER}/observation_weights.csv",
        f"{ESTIMATION_FOLDER}/outlier_rejection_metadata.json",
        f"{ESTIMATION_FOLDER}/propagated_formal_errors.npz",
        expand(
            f"{FINAL_EPHEMERIS_FOLDER}/figures/{{figure}}/{{figure}}.pdf",
            figure=FIGURES,
        ),
        expand(
            f"{FINAL_EPHEMERIS_FOLDER}/figures/{{figure}}/{{figure}}.fig",
            figure=FIGURES,
        ),
        expand(
            f"{FINAL_EPHEMERIS_FOLDER}/tables/final_ephemeris_parameters_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        f"{FINAL_EPHEMERIS_FOLDER}/tables/outlier_rejection_summary.tex",
        expand(
            f"{POSTFIT_FOLDER}/{{source}}/residuals/observation_source.json",
            source=SOURCES,
        ),
        expand(
            f"{POSTFIT_FOLDER}/figures/{{figure}}/{{figure}}.pdf",
            figure=POSTFIT_FIGURES,
        ),
        expand(
            f"{POSTFIT_FOLDER}/figures/{{figure}}/{{figure}}.fig",
            figure=POSTFIT_FIGURES,
        ),
