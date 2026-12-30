""" Final ephemeris workflow

Derive the final Triton ephemeris of the thesis.

The chapter fits the Wang et al. (2023) dynamical model to every Triton
observation the pipeline holds - the NSDB ground-based astrometry, the Voyager 2
flyby and the Gaia archive - and reports the solution.

It produces:

Solver
    ``solver_rms``
        Residual RMS per iteration, which is how the convergence is read.
    ``parameter_history``
        Each estimated parameter against iteration, normalized to its
        pre-estimation value.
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
        the shift in units of that formal error.  The pole angles are reported
        in degrees.
    ``postfit_residual_summary``
        Residual RMS, reduced chi-squared, mean normalized residual and
        Ljung-Box score per source, sorted by reference.  The reduced chi-squared
        counts the independent measurements as time clusters rather than
        observations, because the ground-based weighting assigns one sigma per
        timeframe; the nominal ``2 N`` value is reported beside it, and the
        ``Total`` row subtracts the fitted parameters from its own count.
    ``postfit_residual_summary_by_observatory``
        The same statistics grouped by observing station instead of by source, so
        a station that published several datasets contributes one row.  The
        cluster gap is still looked up per set, so a station group that spans
        several sources keeps each set's own gap.
Post-fit residuals
    ``postfit_radec_ground_based``, ``postfit_radec_ground_based_by_source``,
    ``postfit_radec_ground_based_by_observatory``,
    ``postfit_scatter_ground_based``, ``postfit_scatter_ground_based_by_observatory``,
    ``postfit_density_ground_based``,
    ``postfit_radec_voyager``, ``postfit_radec_gaia``, ``postfit_scan_gaia``
        The same six figures the pre-fit chapter draws, but against the fitted
        trajectory instead of NEP097.  ``postfit_radec_ground_based_by_source``
        is the ground-based RA/Dec figure with two encoding channels: the colour
        is the observing station and the marker shape the academic source, so the
        same residuals are read per station and per published dataset at once.  ``postfit_radec_ground_based_by_observatory``
        is that figure sliced to one station per figure, so the datasets measured
        on the same instrument can be compared against each other.
        ``postfit_scatter_ground_based_by_observatory`` is the same slice of the
        RA-vs-Dec scatter: the RA/Dec figure shows a dataset offset in one
        coordinate as a band, the scatter shows an offset in a direction as a
        displaced cloud.  ``postfit_density_ground_based_by_observatory`` is the
        same slice of the density contours, which is the readable form when a
        station's datasets overlap heavily in the residual plane.

To produce those it implements rules to

1. build the observation collection and its standard frame
2. solve the orbit determination problem
3. propagate the fitted covariance over the fitted arc
4. draw the figures and write the table
5. slice the fit's post-rejection collection into the three per-source
   collections, reduce them against the fitted trajectory, then draw the
   post-fit residual figures

The fit itself is one rule: ``solve_estimation.py`` applies the configured
outlier rejection and weighting before it estimates, and saves the
final-iteration trajectory alongside the solution.  That is why this chapter has
no propagation rule and no ``prop_*.yaml``: the post-fit trajectory the figures
need is an artifact of the estimation stage.

The post-fit collections are slices of the collection the fit used, not rebuilt
from the dataset configs.  A rebuilt collection never saw the outlier rejection,
so it still holds the observations the fit discarded and the post-fit figures
would draw them - contradicting the fit's own rejection.  Slicing
``filtered_observations`` keeps the figures and the fit describing the same
observations.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

FINAL_EPHEMERIS_FOLDER = f"{RESULTS_ROOT}/final_ephemeris"

#: The collection stage's artifacts.  The fit consumes both: the collection
#: carries the observations, the frame carries the columns the outlier-rejection
#: and weighting engines read.
COLLECTION_FOLDER = f"{FINAL_EPHEMERIS_FOLDER}/observation_collection"

#: The estimation stage's artifacts.
ESTIMATION_FOLDER = f"{FINAL_EPHEMERIS_FOLDER}/estimation"

#: The post-fit residual stage.  Each source is sliced out of the fit's
#: post-rejection collection and reduced on its own, because the residual
#: plotters draw every row of the collection they are given.
POSTFIT_FOLDER = f"{FINAL_EPHEMERIS_FOLDER}/postfit"

#: The observation sources, each sliced out of the fit's collection and reduced
#: on its own.  The name selects the subset config and the post-fit folder.
SOURCES = [
    "ground_based",
    "voyager",
    "gaia",
]

#: The observing stations the ground-based astrometry comes from, as MPC codes.
#:
#: The per-station residual figures are drawn one per entry, so this list is what
#: decides how many of them exist.  It is the set the ground-based collection
#: actually carries, not every code the MPC catalogue knows: a code with no
#: observations would produce an empty figure.  ``083`` is deliberately absent -
#: its single observation is rejected by the fit's epoch filter, so the post-fit
#: collection has no row for it and the figure would be blank.
GROUND_BASED_OBSERVATORIES = [
    "119",
    "188",
    "286",
    "327",
    "337",
    "673",
    "689",
    "874",
]

#: Every figure the chapter draws.
#:
#: Each name is both the ``figures/<name>/`` folder and the figure part of the
#: output stem, so the rule, the folder and the file name stay in step.  The
#: rule prefixes the stem with the stage, because the figures are uploaded as
#: one flat folder and two chapters' ``rsw_difference`` must not collide.
FIGURES = [
    "solver_rms",
    "parameter_history",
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
    "postfit_radec_ground_based_annual_phase",
    "postfit_radec_ground_based_by_source",
    "postfit_scatter_ground_based",
    "postfit_density_ground_based",
    "postfit_radec_voyager",
    "postfit_radec_gaia",
    "postfit_scan_gaia",
]

#: The per-station post-fit residual figures, one per entry of
#: :data:`GROUND_BASED_OBSERVATORIES`.
#:
#: Kept out of :data:`POSTFIT_FIGURES` because that list is expanded into one
#: path per name, and these names carry a wildcard: the station is part of the
#: file name, so the paths have to be expanded over the station list as well.
POSTFIT_OBSERVATORY_FIGURES = [
    "postfit_radec_ground_based_by_observatory",
    "postfit_scatter_ground_based_by_observatory",
    "postfit_density_ground_based_by_observatory",
]


rule generate_final_observation_collection:
    """Build the collection holding every Triton observation the fit consumes."""

    input:
        # The Voyager 2 table is read through the dataset config, which
        # hydra_dependencies() does not follow, and it carries the reported
        # sigmas the ``reported`` weighting scheme inverts.  Declared so a
        # corrected table invalidates the collection.
        "data/manual/jacobson1991.csv",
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
        f"{FINAL_EPHEMERIS_FOLDER}/figures/solver_rms/final_ephemeris_solver_rms.pdf",
        f"{FINAL_EPHEMERIS_FOLDER}/figures/solver_rms/final_ephemeris_solver_rms.fig",

    params:
        config_name="final_ephemeris/fig_solver_rms",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/figures/solver_rms",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_solver_rms.pdf",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/plot_solver_rms.log",

    shell:
        """
        {PYTHON} scripts/plot_estimation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            estimation_output={input.estimation_output} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_parameter_history:
    """Parameter value per iteration of the final fit, normalized to the initial value."""

    input:
        script=python_dependencies("scripts/plot_estimation_figure.py"),
        config=hydra_dependencies("conf/final_ephemeris/fig_parameter_history.yaml"),
        estimation_output=f"{ESTIMATION_FOLDER}/estimation_output.tudat",

    output:
        f"{FINAL_EPHEMERIS_FOLDER}/figures/parameter_history/final_ephemeris_parameter_history.pdf",
        f"{FINAL_EPHEMERIS_FOLDER}/figures/parameter_history/final_ephemeris_parameter_history.fig",

    params:
        config_name="final_ephemeris/fig_parameter_history",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/figures/parameter_history",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_parameter_history.pdf",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/plot_parameter_history.log",

    shell:
        """
        {PYTHON} scripts/plot_estimation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            estimation_output={input.estimation_output} \
            +output_file={params.output_file} \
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
        f"{FINAL_EPHEMERIS_FOLDER}/figures/rsw_difference/final_ephemeris_rsw_difference.pdf",
        f"{FINAL_EPHEMERIS_FOLDER}/figures/rsw_difference/final_ephemeris_rsw_difference.fig",

    params:
        config_name="final_ephemeris/fig_rsw_difference",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/figures/rsw_difference",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_rsw_difference.pdf",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/plot_rsw_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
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
        f"{FINAL_EPHEMERIS_FOLDER}/figures/covariance_correlations/final_ephemeris_covariance_correlations.pdf",
        f"{FINAL_EPHEMERIS_FOLDER}/figures/covariance_correlations/final_ephemeris_covariance_correlations.fig",

    params:
        config_name="final_ephemeris/fig_covariance_correlations",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/figures/covariance_correlations",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_covariance_correlations.pdf",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/plot_covariance_correlations.log",

    shell:
        """
        {PYTHON} scripts/plot_estimation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            estimation_output={input.estimation_output} \
            +output_file={params.output_file} \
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
        config=hydra_dependencies("conf/final_ephemeris/calc_propagate_covariance.yaml"),
        estimation_output=f"{ESTIMATION_FOLDER}/estimation_output.tudat",
        simulation_result=f"{ESTIMATION_FOLDER}/final_iteration_simulation_results.tudat",

    output:
        f"{ESTIMATION_FOLDER}/propagated_formal_errors.npz",

    params:
        config_name="final_ephemeris/calc_propagate_covariance",
        folder=ESTIMATION_FOLDER,

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/propagate_covariance.log",

    shell:
        """
        {PYTHON} scripts/propagate_covariance.py \
            --config-name {params.config_name} \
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
        f"{FINAL_EPHEMERIS_FOLDER}/figures/formal_errors_rsw/final_ephemeris_formal_errors_rsw.pdf",
        f"{FINAL_EPHEMERIS_FOLDER}/figures/formal_errors_rsw/final_ephemeris_formal_errors_rsw.fig",

    params:
        config_name="final_ephemeris/fig_formal_errors_rsw",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/figures/formal_errors_rsw",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_formal_errors_rsw.pdf",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/plot_formal_errors_rsw.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            formal_errors={input.formal_errors} \
            +output_file={params.output_file} \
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
        f"{FINAL_EPHEMERIS_FOLDER}/figures/error_ratio/final_ephemeris_error_ratio.pdf",
        f"{FINAL_EPHEMERIS_FOLDER}/figures/error_ratio/final_ephemeris_error_ratio.fig",

    params:
        config_name="final_ephemeris/fig_error_ratio",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/figures/error_ratio",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_error_ratio.pdf",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/plot_error_ratio.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            formal_errors={input.formal_errors} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule write_outlier_rejection_summary:
    """Observations rejected per observation set, as an A&A table.

    The counts come from the complementary pair the estimation stage writes: the
    collection saved with its pre-fit residuals (every row present, so it
    supplies the total) and the post-rejection collection (diffing the two marks
    the rejected rows).  This is the same diff the outlier-rejection figure uses.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.  The shared fragment its
        # ``defaults`` list pulls in is declared separately for the same reason.
        "conf/tables/_source_labels.yaml",
        "conf/final_ephemeris/table_outlier_rejection_summary.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/final_ephemeris/write_outlier_rejection_summary.yaml"),
        observations=f"{ESTIMATION_FOLDER}/prefit_residuals_observations.tudat",
        filtered_observations=f"{ESTIMATION_FOLDER}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix; only
        # a multi-style config produces ``<name>_<style>.tex``.
        f"{FINAL_EPHEMERIS_FOLDER}/tables/outlier_rejection_summary/"
        f"outlier_rejection_summary.csv",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/outlier_rejection_summary/"
        f"outlier_rejection_summary.md",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/outlier_rejection_summary/"
        f"outlier_rejection_summary.tex",

    params:
        config_name="final_ephemeris/write_outlier_rejection_summary",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/tables/outlier_rejection_summary",
        table_config="conf/final_ephemeris/table_outlier_rejection_summary.yaml",
        output_name="outlier_rejection_summary",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/tables/outlier_rejection_summary/"
        f"outlier_rejection_summary.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            observations={input.observations} \
            filtered_observations={input.filtered_observations} \
            standard_frame={input.standard_frame} \
            output_name={params.output_name} \
            > {log} 2>&1
        """


rule write_final_ephemeris_parameters:
    """A priori vs final parameter values of the final ephemeris."""

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/final_ephemeris/table_final_ephemeris_parameters.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/final_ephemeris/write_final_ephemeris_parameters.yaml"),
        estimation_output=f"{ESTIMATION_FOLDER}/estimation_output.tudat",

    output:
        # One LaTeX file per style the table config names (booktabs and aa).
        f"{FINAL_EPHEMERIS_FOLDER}/tables/final_ephemeris_parameters/"
        f"final_ephemeris_parameters.csv",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/final_ephemeris_parameters/"
        f"final_ephemeris_parameters.md",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/final_ephemeris_parameters/"
        f"final_ephemeris_parameters_booktabs.tex",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/final_ephemeris_parameters/"
        f"final_ephemeris_parameters_aa.tex",

    params:
        config_name="final_ephemeris/write_final_ephemeris_parameters",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/tables/final_ephemeris_parameters",
        table_config="conf/final_ephemeris/table_final_ephemeris_parameters.yaml",
        output_name="final_ephemeris_parameters",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/tables/final_ephemeris_parameters/"
        f"final_ephemeris_parameters.log",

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


rule write_postfit_residual_summary:
    """Post-fit residual statistics per source, as an A&A table.

    One row per reference, with the residual RMS, the reduced chi-squared, the
    mean normalized residual per component and the Ljung-Box score.  This is the
    post-fit counterpart of the pre-fit summary: that table says how far NEP097
    sits from the observations, this one says how well the fitted trajectory
    explains them.

    The reduced chi-squared counts the independent measurements as *time
    clusters*, not observations.  The ground-based weighting assigns one sigma
    per timeframe, so every observation in a night shares a single scale error
    and the night is the independent unit; counting observations drives
    ``chi2/nu`` to ~0.02-0.12 and reads as a fit that is too good.  The nominal
    ``2 N`` value is reported beside it so the effect is visible, and the
    ``N_ind`` column is the count the clustered value divides by.

    A set whose weight matrix is full (or block-diagonal) already models the
    correlation between its observations, so it counts every observation.  That
    is Gaia: its weights are block-diagonal within a transit, so its two
    chi-squared columns agree.  Voyager 2 is not clustered either, because its
    ``layered`` strategy assigns fixed a-priori sigmas rather than a scale
    estimated from the data.

    The table reads the fit's *filtered* collection, not the pre-rejection one:
    its sets carry the weights the fit applied, and its observation order is the
    order ``final_residuals`` is laid out in.
    """

    input:
        # The shared fragments the table config's ``defaults`` list pulls in are
        # declared separately, because the loader that resolves that list is not
        # the Hydra composer, so hydra_dependencies() below does not see them.
        "conf/final_ephemeris/_postfit_residual_summary.yaml",
        "conf/tables/_source_labels.yaml",
        # The table config itself is named by a plain key for the same reason.
        "conf/final_ephemeris/table_postfit_residual_summary.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/final_ephemeris/write_postfit_residual_summary.yaml"),
        estimation_output=f"{ESTIMATION_FOLDER}/estimation_output.tudat",
        observations=f"{ESTIMATION_FOLDER}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary/"
        f"postfit_residual_summary.csv",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary/"
        f"postfit_residual_summary.md",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary/"
        f"postfit_residual_summary.tex",

    params:
        config_name="final_ephemeris/write_postfit_residual_summary",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary",
        table_config="conf/final_ephemeris/table_postfit_residual_summary.yaml",
        output_name="postfit_residual_summary",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary/"
        f"postfit_residual_summary.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            estimation_output={input.estimation_output} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            output_name={params.output_name} \
            > {log} 2>&1
        """


rule write_postfit_residual_summary_by_observatory:
    """Post-fit residual statistics per observing station, as an A&A table.

    The same statistics as ``write_postfit_residual_summary``, grouped by
    ``observatory_code`` instead of by ``source_set_id``.  The two answer
    different questions about one fit: the per-source table says how well it
    explains each published dataset, this one says how well it explains each
    station, pooling the several datasets a station published into one row.  A
    station that published twice - Flagstaff, Pico dos Dias, Sheshan - therefore
    contributes one row here and two or more there.

    The statistics are pooled over the group's sets, and the cluster gap is still
    looked up per set from its ``source_set_id``, so a station group that spans
    several sources keeps each set's own gap: the independent count is the sum of
    the per-set counts rather than a re-clustering of the pooled epochs.

    The rows are named from ``conf/tables/_observatory_labels.yaml`` rather than
    by the raw MPC code, and the spacecraft identifiers (``Gaia``, ``Voyager 2``)
    fall back to themselves because they are not ground stations.
    """

    input:
        # The shared fragments the table config's ``defaults`` list pulls in are
        # declared separately, because the loader that resolves that list is not
        # the Hydra composer, so hydra_dependencies() below does not see them.
        "conf/final_ephemeris/_postfit_residual_summary.yaml",
        "conf/tables/_observatory_labels.yaml",
        # The table config itself is named by a plain key for the same reason.
        "conf/final_ephemeris/table_postfit_residual_summary_by_observatory.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies(
            "conf/final_ephemeris/write_postfit_residual_summary_by_observatory.yaml"
        ),
        estimation_output=f"{ESTIMATION_FOLDER}/estimation_output.tudat",
        observations=f"{ESTIMATION_FOLDER}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary_by_observatory/"
        f"postfit_residual_summary_by_observatory.csv",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary_by_observatory/"
        f"postfit_residual_summary_by_observatory.md",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary_by_observatory/"
        f"postfit_residual_summary_by_observatory.tex",

    params:
        config_name="final_ephemeris/write_postfit_residual_summary_by_observatory",
        folder=f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary_by_observatory",
        table_config="conf/final_ephemeris/table_postfit_residual_summary_by_observatory.yaml",
        output_name="postfit_residual_summary_by_observatory",

    log:
        f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary_by_observatory/"
        f"postfit_residual_summary_by_observatory.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            estimation_output={input.estimation_output} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            output_name={params.output_name} \
            > {log} 2>&1
        """


rule subset_postfit_observations:
    """Take the collection of one source out of the fit's post-rejection collection.

    The three sources are separated because the residual plotters draw every row
    of the collection they are given: the ground-based figure must not show
    Voyager 2 or Gaia, and the two Gaia figures must show nothing else.

    The slice is taken from the estimation stage's ``filtered_observations``
    rather than rebuilt from the dataset configs.  A rebuilt collection never
    saw the outlier rejection, so it still holds the observations the fit
    discarded and the post-fit figures would draw them - which is exactly what
    the fit's own rejection says should not be there.  Slicing the collection
    the fit used keeps the figures and the fit describing the same observations.
    """

    input:
        script=python_dependencies("scripts/subset_observation_collection.py"),
        config=lambda wildcards: hydra_dependencies(
            f"conf/final_ephemeris/subset_postfit_{wildcards.source}.yaml"
        ),
        observations=f"{ESTIMATION_FOLDER}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        f"{POSTFIT_FOLDER}/{{source}}/observations.tudat",
        f"{POSTFIT_FOLDER}/{{source}}/standard_frame.parquet",

    wildcard_constraints:
        source="|".join(SOURCES),

    params:
        config_name=lambda wildcards: f"final_ephemeris/subset_postfit_{wildcards.source}",
        folder=lambda wildcards: f"{POSTFIT_FOLDER}/{wildcards.source}",

    log:
        f"{POSTFIT_FOLDER}/{{source}}/subset_observations.log",

    shell:
        """
        {PYTHON} scripts/subset_observation_collection.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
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
        f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based/final_ephemeris_postfit_radec_ground_based.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based/final_ephemeris_postfit_radec_ground_based.fig",

    params:
        config_name="final_ephemeris/fig_postfit_radec_ground_based",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_postfit_radec_ground_based.pdf",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_radec_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_postfit_radec_ground_based_annual_phase:
    """RA/Dec post-fit residuals of the ground-based astrometry, folded by year.

    ``plot_postfit_radec_ground_based`` with the epoch replaced by the day of the
    year: every observation is placed at its position within the calendar year,
    so the years overlay and an annually repeating systematic lines up in one
    column instead of being spread across a century of epochs.

    It reads the same artifacts as the epoch figure, so the two cannot disagree
    about which residuals they draw.
    """

    input:
        observations=f"{POSTFIT_FOLDER}/ground_based/residuals/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/ground_based/residuals/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/final_ephemeris/fig_postfit_radec_ground_based_annual_phase.yaml"
        ),

    output:
        f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based_annual_phase/final_ephemeris_postfit_radec_ground_based_annual_phase.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based_annual_phase/final_ephemeris_postfit_radec_ground_based_annual_phase.fig",

    params:
        config_name="final_ephemeris/fig_postfit_radec_ground_based_annual_phase",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based_annual_phase",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_postfit_radec_ground_based_annual_phase.pdf",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_radec_ground_based_annual_phase.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_postfit_radec_ground_based_by_source:
    """RA/Dec post-fit residuals of the ground-based astrometry, per station and source.

    The same residuals as ``plot_postfit_radec_ground_based``, but encoding two
    provenance columns at once: the colour says which station recorded the
    observation (``group_by: observatory_code``) and the marker shape says which
    academic source published it (``marker_by: source_set_id``).  The two figures
    answer different questions about one fit: the per-observatory one says how
    well it explains each station, this one says how well it explains each
    published dataset - and, because the colour carries the station, whether a
    dataset's residuals follow its station's systematics or its own.

    The channels are resolved independently, so a station that published several
    datasets is one colour in several markers, and a dataset observed from
    several stations is one marker in several colours.  The figure therefore
    carries one legend per channel, stacked below the axes.

    The station is the colour because the palette has to supply one
    distinguishable colour per value and there are eight stations against
    twenty-two sources; the marker cycle can repeat shapes across colours, so the
    source is the marker.  The marker legend names each source from the shared
    ``source_labels`` mapping the tables use, so it prints a citation rather than
    the ``nm0008`` identifier.
    """

    input:
        observations=f"{POSTFIT_FOLDER}/ground_based/residuals/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/ground_based/residuals/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/final_ephemeris/fig_postfit_radec_ground_based_by_source.yaml"
        ),

    output:
        f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based_by_source/final_ephemeris_postfit_radec_ground_based_by_source.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based_by_source/final_ephemeris_postfit_radec_ground_based_by_source.fig",

    params:
        config_name="final_ephemeris/fig_postfit_radec_ground_based_by_source",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based_by_source",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_postfit_radec_ground_based_by_source.pdf",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_radec_ground_based_by_source.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_postfit_radec_ground_based_by_observatory:
    """RA/Dec post-fit residuals of one station, grouped by academic source.

    ``plot_postfit_radec_ground_based_by_source`` with a ``select`` added: the
    same residuals and the same series, sliced to one observing station.  The
    by-source figure spreads its series over eight stations, so it cannot show
    whether the datasets measured on one instrument agree with each other; this
    one can, because every series in it comes from the same station.

    The station is a wildcard rather than eight rules, because the eight figures
    differ only in the value the config interpolates.  ``select`` in the figure
    config is written against that value, so the rule overrides one key and the
    config does the slicing.

    The override is quoted (``observatory='689'``) because the code is a string
    key into ``observatory_labels``: an unquoted ``689`` is an integer, and Hydra
    cannot interpolate an integer as a config key.
    """

    input:
        observations=f"{POSTFIT_FOLDER}/ground_based/residuals/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/ground_based/residuals/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=lambda wildcards: hydra_dependencies(
            "conf/final_ephemeris/fig_postfit_radec_ground_based_by_observatory.yaml",
            overrides=[f"observatory='{wildcards.observatory}'"],
        ),

    output:
        f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based_by_observatory/final_ephemeris_postfit_radec_ground_based_by_observatory_{{observatory}}.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based_by_observatory/final_ephemeris_postfit_radec_ground_based_by_observatory_{{observatory}}.fig",

    wildcard_constraints:
        observatory="|".join(GROUND_BASED_OBSERVATORIES),

    params:
        config_name="final_ephemeris/fig_postfit_radec_ground_based_by_observatory",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_radec_ground_based_by_observatory",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            "final_ephemeris_postfit_radec_ground_based_by_observatory_"
            f"{wildcards.observatory}.pdf"
        ),

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_radec_ground_based_by_observatory_{{observatory}}.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            observatory='{wildcards.observatory}' \
            +output_file={params.output_file} \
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
        f"{POSTFIT_FOLDER}/figures/postfit_scatter_ground_based/final_ephemeris_postfit_scatter_ground_based.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_scatter_ground_based/final_ephemeris_postfit_scatter_ground_based.fig",

    params:
        config_name="final_ephemeris/fig_postfit_scatter_ground_based",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_scatter_ground_based",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_postfit_scatter_ground_based.pdf",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_scatter_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_postfit_scatter_ground_based_by_observatory:
    """RA/Dec post-fit residual scatter of one station, per academic source.

    ``plot_postfit_scatter_ground_based`` with a ``select`` added: the same RA-vs-
    Dec cloud, sliced to one observing station and grouped by published dataset
    instead of by station.  Grouping by the station would draw a single marker
    shape once the slice is applied, so the shapes have to be the datasets for the
    figure to say anything.

    The RA/Dec figure shows the residuals against time, which is where a dataset
    offset in one coordinate shows up as a band; this one shows RA against Dec,
    which is where a dataset offset in a *direction* shows up as a displaced
    cloud.  Both are drawn per station so the datasets of one instrument can be
    compared.

    The station is a wildcard rather than eight rules, because the figures differ
    only in the value the config interpolates.  ``select`` in the figure config is
    written against that value, so the rule overrides one key and the config does
    the slicing.

    The override is quoted (``observatory='689'``) because the code is a string
    key into ``observatory_labels``: an unquoted ``689`` is an integer, and Hydra
    cannot interpolate an integer as a config key.
    """

    input:
        observations=f"{POSTFIT_FOLDER}/ground_based/residuals/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/ground_based/residuals/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=lambda wildcards: hydra_dependencies(
            "conf/final_ephemeris/fig_postfit_scatter_ground_based_by_observatory.yaml",
            overrides=[f"observatory='{wildcards.observatory}'"],
        ),

    output:
        f"{POSTFIT_FOLDER}/figures/postfit_scatter_ground_based_by_observatory/final_ephemeris_postfit_scatter_ground_based_by_observatory_{{observatory}}.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_scatter_ground_based_by_observatory/final_ephemeris_postfit_scatter_ground_based_by_observatory_{{observatory}}.fig",

    wildcard_constraints:
        observatory="|".join(GROUND_BASED_OBSERVATORIES),

    params:
        config_name="final_ephemeris/fig_postfit_scatter_ground_based_by_observatory",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_scatter_ground_based_by_observatory",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            "final_ephemeris_postfit_scatter_ground_based_by_observatory_"
            f"{wildcards.observatory}.pdf"
        ),

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_scatter_ground_based_by_observatory_{{observatory}}.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            observatory='{wildcards.observatory}' \
            +output_file={params.output_file} \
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
        f"{POSTFIT_FOLDER}/figures/postfit_density_ground_based/final_ephemeris_postfit_density_ground_based.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_density_ground_based/final_ephemeris_postfit_density_ground_based.fig",

    params:
        config_name="final_ephemeris/fig_postfit_density_ground_based",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_density_ground_based",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_postfit_density_ground_based.pdf",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_density_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_postfit_density_ground_based_by_observatory:
    """RA/Dec post-fit residual density of one station, per academic source.

    ``plot_postfit_density_ground_based`` with a ``select`` added: the same
    contour sets, sliced to one observing station and grouped by published dataset
    instead of by station.  Grouping by the station would draw a single contour
    set once the slice is applied, so the sets have to be the datasets for the
    figure to say anything.

    A station's datasets overlap heavily in the residual plane, so a scatter of
    them hides which cloud belongs to which dataset.  A contour set per dataset
    shows each one's shape and centre, which is what makes a systematic in one
    reduction visible.

    The station is a wildcard rather than eight rules, because the figures differ
    only in the value the config interpolates.  ``select`` in the figure config is
    written against that value, so the rule overrides one key and the config does
    the slicing.

    The override is quoted (``observatory='689'``) because the code is a string
    key into ``observatory_labels``: an unquoted ``689`` is an integer, and Hydra
    cannot interpolate an integer as a config key.
    """

    input:
        observations=f"{POSTFIT_FOLDER}/ground_based/residuals/observations.tudat",
        standard_frame=f"{POSTFIT_FOLDER}/ground_based/residuals/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=lambda wildcards: hydra_dependencies(
            "conf/final_ephemeris/fig_postfit_density_ground_based_by_observatory.yaml",
            overrides=[f"observatory='{wildcards.observatory}'"],
        ),

    output:
        f"{POSTFIT_FOLDER}/figures/postfit_density_ground_based_by_observatory/final_ephemeris_postfit_density_ground_based_by_observatory_{{observatory}}.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_density_ground_based_by_observatory/final_ephemeris_postfit_density_ground_based_by_observatory_{{observatory}}.fig",

    wildcard_constraints:
        observatory="|".join(GROUND_BASED_OBSERVATORIES),

    params:
        config_name="final_ephemeris/fig_postfit_density_ground_based_by_observatory",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_density_ground_based_by_observatory",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            "final_ephemeris_postfit_density_ground_based_by_observatory_"
            f"{wildcards.observatory}.pdf"
        ),

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_density_ground_based_by_observatory_{{observatory}}.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            observatory='{wildcards.observatory}' \
            +output_file={params.output_file} \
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
        f"{POSTFIT_FOLDER}/figures/postfit_radec_voyager/final_ephemeris_postfit_radec_voyager.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_radec_voyager/final_ephemeris_postfit_radec_voyager.fig",

    params:
        config_name="final_ephemeris/fig_postfit_radec_voyager",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_radec_voyager",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_postfit_radec_voyager.pdf",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_radec_voyager.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            +output_file={params.output_file} \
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
        f"{POSTFIT_FOLDER}/figures/postfit_radec_gaia/final_ephemeris_postfit_radec_gaia.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_radec_gaia/final_ephemeris_postfit_radec_gaia.fig",

    params:
        config_name="final_ephemeris/fig_postfit_radec_gaia",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_radec_gaia",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_postfit_radec_gaia.pdf",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_radec_gaia.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            +output_file={params.output_file} \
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
        f"{POSTFIT_FOLDER}/figures/postfit_scan_gaia/final_ephemeris_postfit_scan_gaia.pdf",
        f"{POSTFIT_FOLDER}/figures/postfit_scan_gaia/final_ephemeris_postfit_scan_gaia.fig",

    params:
        config_name="final_ephemeris/fig_postfit_scan_gaia",
        folder=f"{POSTFIT_FOLDER}/figures/postfit_scan_gaia",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="final_ephemeris_postfit_scan_gaia.pdf",

    log:
        f"{POSTFIT_FOLDER}/plot_postfit_scan_gaia.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule all_final_ephemeris:
    input:
        f"{ESTIMATION_FOLDER}/estimation_log.log",
        f"{ESTIMATION_FOLDER}/observation_weights.csv",
        f"{ESTIMATION_FOLDER}/outlier_rejection_metadata.json",
        f"{ESTIMATION_FOLDER}/propagated_formal_errors.npz",
        expand(
            f"{FINAL_EPHEMERIS_FOLDER}/figures/{{figure}}/final_ephemeris_{{figure}}.pdf",
            figure=FIGURES,
        ),
        expand(
            f"{FINAL_EPHEMERIS_FOLDER}/figures/{{figure}}/final_ephemeris_{{figure}}.fig",
            figure=FIGURES,
        ),
        expand(
            f"{FINAL_EPHEMERIS_FOLDER}/tables/final_ephemeris_parameters/"
            f"final_ephemeris_parameters_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        f"{FINAL_EPHEMERIS_FOLDER}/tables/outlier_rejection_summary/"
        f"outlier_rejection_summary.tex",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary/"
        f"postfit_residual_summary.tex",
        f"{FINAL_EPHEMERIS_FOLDER}/tables/postfit_residual_summary_by_observatory/"
        f"postfit_residual_summary_by_observatory.tex",
        expand(
            f"{POSTFIT_FOLDER}/{{source}}/residuals/observation_source.json",
            source=SOURCES,
        ),
        expand(
            f"{POSTFIT_FOLDER}/figures/{{figure}}/final_ephemeris_{{figure}}.pdf",
            figure=POSTFIT_FIGURES,
        ),
        expand(
            f"{POSTFIT_FOLDER}/figures/{{figure}}/final_ephemeris_{{figure}}.fig",
            figure=POSTFIT_FIGURES,
        ),
        # The per-station figures carry the station in the file name, so they are
        # expanded over the station list as well as the figure list.
        expand(
            f"{POSTFIT_FOLDER}/figures/{{figure}}/final_ephemeris_{{figure}}_{{observatory}}.pdf",
            figure=POSTFIT_OBSERVATORY_FIGURES,
            observatory=GROUND_BASED_OBSERVATORIES,
        ),
        expand(
            f"{POSTFIT_FOLDER}/figures/{{figure}}/final_ephemeris_{{figure}}_{{observatory}}.fig",
            figure=POSTFIT_OBSERVATORY_FIGURES,
            observatory=GROUND_BASED_OBSERVATORIES,
        ),
