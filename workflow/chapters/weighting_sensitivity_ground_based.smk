""" Weighting sensitivity workflow

Ask whether the choice of ground-based weighting scheme changes the Triton
ephemeris.

The chapter fits the same simplified dynamical model three times, once per
ground-based weighting scheme, and reports how the solutions differ.  The three
schemes are the thesis candidates:

``id``
    Per file: one sigma per observation file, from that file's residual RMS.
``timeframe``
    Per timeframe: one sigma per night, descaled by ``sqrt(n_t)``.
``hybrid_geometric_v2``
    Scaled hybrid geometric: the per-file and per-timeframe sigmas combined
    geometrically.  This is the scheme the final ephemeris uses, so it is the
    baseline the other two are read against.

The Gaia and Voyager 2 observations keep the fixed weighting the final ephemeris
uses, so they are identical across the three fits and cannot contribute to the
differences.  That is what makes the study a sensitivity analysis of the
*ground-based* scheme.

It produces, per scheme:

Figures
    ``normalized_residuals``
        Post-fit normalized residuals, grouped by observatory.
    ``normalized_residuals_by_cluster``
        The same residuals, grouped by the clusters the scheme partitioned the
        data into.  A per-timeframe scheme assigns one sigma per night, so this
        is the figure that shows whether the residuals of one night share a
        scale.
    ``postfit_residuals``
        The residuals themselves in arcseconds, grouped by observatory.  Read
        against ``normalized_residuals`` it separates how large a residual is
        from how large it is against the sigma the scheme assigned it.
    ``rsw_difference``
        The fitted trajectory minus the kernel Triton ephemeris, decomposed into
        the RSW frame.
    ``equinoctial_difference``
        The same departure expressed as modified equinoctial elements, which is
        the orbit-averaged view of it.
Table
    ``weighting_sensitivity_ground_based``
        Residual RMS, reduced chi-squared, mean normalized residual per component
        and the Ljung-Box statistic, one row per scheme.
    ``weights_by_source_<scheme>``
        The sigmas one scheme assigned, one row per ground-based source, with the
        number of distinct sigmas it assigned in that source and the two scores
        that say whether those sigmas were honest.
    ``weights_overview``
        The same statistics pooled over every ground-based source, one row per
        scheme, which is how much the choice of scheme moves the weights before
        any fit is compared.

plus six figures comparing the three schemes:

    ``normalized_residuals_comparison``
        The schemes' normalized residuals, one row per component, each row pairing
        the residuals against epoch with the distribution of the same values.  The
        distribution is how much the weighting choice changes the residual spread.
    ``rsw_difference_comparison``
        The three RSW differences overlaid, which is how much the weighting
        choice moves the ephemeris.
    ``equinoctial_difference_comparison``
        The three modified equinoctial differences overlaid, which is the same
        question asked in the orbit-averaged elements.
    ``formal_errors_rsw_comparison``
        The three propagated 1-sigma formal errors overlaid, one curve per scheme
        in each RSW panel, which is how much the weighting choice changes how
        well the ephemeris is determined.
    ``error_ratio_comparison``
        The three true-to-formal error ratios overlaid, one curve per scheme in
        each RSW panel, which is whether the schemes' solutions are as good as
        their own uncertainty budgets claim.
    ``weights_comparison``
        The 1σ each scheme assigned, one series per scheme, with the distribution
        of the same values beside it.  The figures above compare the fits; this
        one shows the quantity the fits inherit, before any fit is compared.

To produce those it implements rules to

1. solve the orbit determination problem once per scheme
2. propagate each fit's covariance over the fitted arc
3. draw the two residual figures, the RSW figure and the equinoctial figure per
   scheme
4. draw the five comparison figures and write the goodness-of-fit table
5. write the weight-assignment table per scheme and the overview that pools them

The collection is the final ephemeris' own, so the three fits see exactly the
observations the reference solution saw.  The dynamics model is the simplified
Jacobson (2009) field with the inner moons folded into Neptune's GM, which is
cheaper than the final ephemeris' point-mass model and isolates the weighting
from the dynamics.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER = f"{RESULTS_ROOT}/weighting_sensitivity_ground_based"

#: The weighting schemes under test, in the order the table and the comparison
#: figure show them.  The key is the ``weighting_sensitivity_ground_based/scheme`` config group entry
#: and the value is the label the figures and the table display.
SCHEMES = {
    "id": "Per file",
    "timeframe": "Per timeframe",
    "hybrid_geometric_v2": "Scaled hybrid geometric",
}

#: The collection the three fits consume.  It is the final ephemeris' own, so the
#: fits see exactly the observations the reference solution saw.
COLLECTION_FOLDER = f"{RESULTS_ROOT}/final_ephemeris/observation_collection"

#: The figures drawn once per scheme.
SCHEME_FIGURES = [
    "normalized_residuals",
    "normalized_residuals_by_cluster",
    "postfit_residuals",
    "mahalanobis_residuals",
    "whitened_residual_scatter",
    "rsw_difference",
    "equinoctial_difference",
]


def _ground_based_scheme_folder(scheme: str) -> str:
    """Return the folder holding one scheme's artifacts."""
    return f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{scheme}"


rule estimate_weighting_sensitivity:
    """Solve the orbit determination problem for one weighting scheme.

    The scheme is selected with the ``weighting_sensitivity_ground_based/scheme`` config group, which
    replaces only the ground-based default and inherits the Gaia and Voyager 2
    overrides from ``/weighting: voyager_fixed_gaia_fixed_scan``.

    ``touch()`` on the solution artifacts because a diverged fit writes no
    artifacts at all - it records the divergence in ``estimation_diverged.json``
    instead and the stage still succeeds.  The figure rules read that sidecar and
    publish a placeholder carrying the reason.
    """

    input:
        script=python_dependencies("scripts/solve_estimation.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/estimation.yaml",
            overrides=["weighting_sensitivity_ground_based/scheme=id"],
        ),
        observations=f"{COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        touch(f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat"),
        touch(f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat"),
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_log.log",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/observation_weights.csv",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/outlier_rejection_metadata.json",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/prefit_residuals_observations.tudat",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_ground_based/estimation",
        folder=lambda wildcards: _ground_based_scheme_folder(wildcards.scheme),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation.log",

    shell:
        """
        {PYTHON} scripts/solve_estimation.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            weighting_sensitivity_ground_based/scheme={wildcards.scheme} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule propagate_weighting_sensitivity_ground_based_covariance:
    """Propagate one scheme's fitted covariance over the fitted arc.

    The stage rebuilds the state transition interface from the variational
    results the estimation output carries, so it runs in a fresh process and does
    not need the estimator that produced the fit.

    The archive it writes is what the formal-error comparison figure reads.  It
    is written next to the fit rather than into the stage's own run directory, so
    each scheme's archive sits with the artifacts it describes; ``output_file``
    is what moves it there.

    ``touch()`` on the archive because a diverged fit has no covariance to
    propagate: the stage logs the reason and writes nothing, and the comparison
    figure drops the missing archive instead of failing.
    """

    input:
        script=python_dependencies("scripts/propagate_covariance.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/calc_propagate_covariance.yaml"
        ),
        estimation_output=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",
        simulation_result=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",

    output:
        touch(f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/propagated_formal_errors.npz"),

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_ground_based/calc_propagate_covariance",
        folder=lambda wildcards: f"{_ground_based_scheme_folder(wildcards.scheme)}/propagate_covariance",
        # Relative to the run directory, so the archive lands next to the fit
        # rather than in the stage's own folder.
        output_file="../propagated_formal_errors.npz",

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/propagate_covariance.log",

    shell:
        """
        {PYTHON} scripts/propagate_covariance.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            weighting_sensitivity_ground_based/scheme={wildcards.scheme} \
            estimation_output={input.estimation_output} \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_residuals:
    """Post-fit normalized residuals of one scheme, grouped by observatory.

    The figure reads the estimation output as well as the collection, because the
    estimator's residuals are only in that artifact; the script writes them back
    onto the collection before building the access layer.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_ground_based/fig_normalized_residuals.yaml"),
        observations=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/normalized_residuals/"
        f"weighting_sensitivity_ground_based_normalized_residuals_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/normalized_residuals/"
        f"weighting_sensitivity_ground_based_normalized_residuals_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_ground_based/fig_normalized_residuals",
        folder=lambda wildcards: f"{_ground_based_scheme_folder(wildcards.scheme)}/figures/normalized_residuals",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: f"weighting_sensitivity_ground_based_normalized_residuals_{wildcards.scheme}.pdf",

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/plot_normalized_residuals.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            estimation_output={input.estimation_output} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_postfit_residuals:
    """Post-fit residuals of one scheme in arcseconds, grouped by observatory.

    ``plot_weighting_sensitivity_residuals`` divides each residual by the sigma
    the scheme assigned; this figure draws it as measured.  Read together they
    separate how large a residual is from how large it is against the weight the
    scheme chose for it, which is what the study varies.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_ground_based/fig_postfit_residuals.yaml"),
        observations=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/postfit_residuals/"
        f"weighting_sensitivity_ground_based_postfit_residuals_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/postfit_residuals/"
        f"weighting_sensitivity_ground_based_postfit_residuals_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_ground_based/fig_postfit_residuals",
        folder=lambda wildcards: f"{_ground_based_scheme_folder(wildcards.scheme)}/figures/postfit_residuals",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: f"weighting_sensitivity_ground_based_postfit_residuals_{wildcards.scheme}.pdf",

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/plot_postfit_residuals.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            estimation_output={input.estimation_output} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_residuals_by_cluster:
    """Post-fit normalized residuals of one scheme, grouped by its clustering.

    The cluster columns come from the scheme's own weights report, which the
    script joins onto the standard frame.  A scheme that reports no cluster
    identifier (``id`` weights one sigma per file) falls back to the dataset,
    which is the unit it actually partitions on.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_normalized_residuals_by_cluster.yaml"
        ),
        observations=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",
        weights_report=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/observation_weights.csv",

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/normalized_residuals_by_cluster/"
        f"weighting_sensitivity_ground_based_normalized_residuals_by_cluster_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/normalized_residuals_by_cluster/"
        f"weighting_sensitivity_ground_based_normalized_residuals_by_cluster_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_ground_based/fig_normalized_residuals_by_cluster",
        folder=lambda wildcards: (
            f"{_ground_based_scheme_folder(wildcards.scheme)}/figures/normalized_residuals_by_cluster"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: f"weighting_sensitivity_ground_based_normalized_residuals_by_cluster_{wildcards.scheme}.pdf",

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/plot_normalized_residuals_by_cluster.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            estimation_output={input.estimation_output} \
            weights_report={input.weights_report} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_mahalanobis:
    """Post-fit Mahalanobis distance of one scheme, grouped by observatory.

    The Mahalanobis distance is the right normalization for this study because
    ``hybrid_geometric_v2``'s weights are correlated: its systematic part couples
    every pair of observations in a night, so dividing each residual by its own
    marginal sigma would leave that correlation in and inflate the variance.  The
    distance is invariant to the whitening factor, so it is the honest
    per-observation calibration diagnostic.

    The figure reads the estimation output as well as the collection, because the
    estimator's residuals are only in that artifact; the script writes them back
    onto the collection before building the access layer.  The config sets
    ``basis: canonical`` because the ground-based observations record no scan
    angle.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_mahalanobis_residuals.yaml"
        ),
        observations=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/mahalanobis_residuals/"
        f"weighting_sensitivity_ground_based_mahalanobis_residuals_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/mahalanobis_residuals/"
        f"weighting_sensitivity_ground_based_mahalanobis_residuals_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_ground_based/fig_mahalanobis_residuals",
        folder=lambda wildcards: (
            f"{_ground_based_scheme_folder(wildcards.scheme)}/figures/mahalanobis_residuals"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"weighting_sensitivity_ground_based_mahalanobis_residuals_{wildcards.scheme}.pdf"
        ),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/plot_mahalanobis_residuals.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            estimation_output={input.estimation_output} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_whitened_scatter:
    """The two whitened residual components of one scheme, as a 2-D cloud.

    The Mahalanobis figure reduces each observation to one number, the length of
    its whitened residual; this one keeps both components, so the *shape* of the
    cloud is visible.  A correctly weighted solution forms a unit-variance circle
    centred on the origin, and a scheme that assigns correlated weights - such as
    ``hybrid_geometric_v2``, whose systematic part couples every pair of
    observations in a night - produces an elongated cloud instead.

    The figure reads the estimation output as well as the collection, because the
    estimator's residuals are only in that artifact; the script writes them back
    onto the collection before building the access layer.  The config sets
    ``basis: canonical`` because the ground-based observations record no scan
    angle.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_whitened_residual_scatter.yaml"
        ),
        observations=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/whitened_residual_scatter/"
        f"weighting_sensitivity_ground_based_whitened_residual_scatter_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/whitened_residual_scatter/"
        f"weighting_sensitivity_ground_based_whitened_residual_scatter_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_ground_based/fig_whitened_residual_scatter",
        folder=lambda wildcards: (
            f"{_ground_based_scheme_folder(wildcards.scheme)}/figures/whitened_residual_scatter"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"weighting_sensitivity_ground_based_whitened_residual_scatter_{wildcards.scheme}.pdf"
        ),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/plot_whitened_residual_scatter.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            estimation_output={input.estimation_output} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_rsw:
    """RSW difference of one scheme's fitted trajectory w.r.t. the kernel values.

    The figure reads the final-iteration trajectory the estimation stage saved,
    so it needs no propagation rule of its own.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_ground_based/fig_rsw_difference.yaml"),
        simulation_result=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/rsw_difference/"
        f"weighting_sensitivity_ground_based_rsw_difference_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/rsw_difference/"
        f"weighting_sensitivity_ground_based_rsw_difference_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_ground_based/fig_rsw_difference",
        folder=lambda wildcards: f"{_ground_based_scheme_folder(wildcards.scheme)}/figures/rsw_difference",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: f"weighting_sensitivity_ground_based_rsw_difference_{wildcards.scheme}.pdf",

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/plot_rsw_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_equinoctial:
    """Modified equinoctial difference of one scheme's fit w.r.t. the kernel values.

    The equinoctial counterpart of ``plot_weighting_sensitivity_rsw``: the same
    departure from the kernel ephemeris, expressed in the orbit-averaged elements
    instead of the local RSW frame.  The figure reads the final-iteration
    trajectory the estimation stage saved, so it needs no propagation rule of its
    own.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_equinoctial_difference.yaml"
        ),
        simulation_result=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/equinoctial_difference/"
        f"weighting_sensitivity_ground_based_equinoctial_difference_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/equinoctial_difference/"
        f"weighting_sensitivity_ground_based_equinoctial_difference_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_ground_based/fig_equinoctial_difference",
        folder=lambda wildcards: (
            f"{_ground_based_scheme_folder(wildcards.scheme)}/figures/equinoctial_difference"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"weighting_sensitivity_ground_based_equinoctial_difference_{wildcards.scheme}.pdf"
        ),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/plot_equinoctial_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_residuals_comparison:
    """The three schemes' post-fit normalized residuals, one row per component.

    The left column plots the residuals against epoch; the right column plots the
    distribution of the same values with a curve fitted to the bin densities, so
    the width of each scheme's residual distribution is read directly rather than
    inferred from the scatter.  The per-scheme figures show how each scheme's
    residuals look; this one shows whether the schemes disagree, which is the
    question the study asks.  Each fit rejected a different set of rows, so each
    has its own filtered collection and the rule passes one per scheme.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_normalized_residuals_comparison.yaml"
        ),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/normalized_residuals_comparison/weighting_sensitivity_ground_based_normalized_residuals_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/normalized_residuals_comparison/weighting_sensitivity_ground_based_normalized_residuals_comparison.fig",

    params:
        config_name="weighting_sensitivity_ground_based/fig_normalized_residuals_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/normalized_residuals_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_ground_based_normalized_residuals_comparison.pdf",
        # One ``label=path`` override per scheme, in the order the figure draws
        # them.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mappings are built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_ground_based_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_ground_based_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/plot_normalized_residuals_comparison.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            standard_frame={input.standard_frame} \
            +labels=[{params.labels}] \
            {params.outputs} \
            {params.collections} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_mahalanobis_comparison:
    """The three schemes' post-fit Mahalanobis distances overlaid on one axes.

    The per-scheme figures show how each scheme's calibration looks; this one
    shows whether the schemes disagree, which is the question the study asks.
    Each fit rejected a different set of rows, so each has its own filtered
    collection and the rule passes one per scheme.

    The distance is invariant to the whitening factor, so the comparison is
    between the *weight matrices* the schemes applied and nothing else - exactly
    the quantity under test.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_mahalanobis_residuals_comparison.yaml"
        ),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_ground_based_mahalanobis_residuals_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_ground_based_mahalanobis_residuals_comparison.fig",

    params:
        config_name="weighting_sensitivity_ground_based/fig_mahalanobis_residuals_comparison",
        folder=(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/mahalanobis_residuals_comparison"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_ground_based_mahalanobis_residuals_comparison.pdf",
        # One ``label=path`` override per scheme, in the order the figure draws
        # them.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mappings are built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_ground_based_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_ground_based_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/plot_mahalanobis_residuals_comparison.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            standard_frame={input.standard_frame} \
            +labels=[{params.labels}] \
            {params.outputs} \
            {params.collections} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """

rule plot_weighting_sensitivity_whitened_scatter_comparison:
    """The three schemes' whitened residual clouds overlaid on one axes.

    The per-scheme figures show how each scheme's calibration looks; this one
    shows whether the schemes disagree, which is the question the study asks.
    Each fit rejected a different set of rows, so each has its own filtered
    collection and the rule passes one per scheme.

    The whitened components are not comparable across schemes in absolute
    orientation - whitening is unique only up to an orthogonal rotation, and each
    scheme's weight matrix factors differently - so the figure compares the spread
    and shape of the clouds, not their orientation.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_whitened_residual_scatter_comparison.yaml"
        ),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_ground_based_whitened_residual_scatter_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_ground_based_whitened_residual_scatter_comparison.fig",

    params:
        config_name="weighting_sensitivity_ground_based/fig_whitened_residual_scatter_comparison",
        folder=(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/whitened_residual_scatter_comparison"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_ground_based_whitened_residual_scatter_comparison.pdf",
        # One ``label=path`` override per scheme, in the order the figure draws
        # them.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mappings are built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_ground_based_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_ground_based_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/plot_whitened_residual_scatter_comparison.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            standard_frame={input.standard_frame} \
            +labels=[{params.labels}] \
            {params.outputs} \
            {params.collections} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_rsw_comparison:
    """The three schemes' RSW differences overlaid on one axes.

    ``relative_position(Triton Spice, Triton)`` is already "kernel minus fitted",
    so the overlay is the three kernel differences; subtracting them again would
    be second-order and is not what the study asks.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_rsw_difference_comparison.yaml"
        ),
        simulation_results=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/rsw_difference_comparison/weighting_sensitivity_ground_based_rsw_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/rsw_difference_comparison/weighting_sensitivity_ground_based_rsw_difference_comparison.fig",

    params:
        config_name="weighting_sensitivity_ground_based/fig_rsw_difference_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/rsw_difference_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_ground_based_rsw_difference_comparison.pdf",
        results=",".join(
            f"{_ground_based_scheme_folder(scheme)}/final_iteration_simulation_results.tudat"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/plot_rsw_difference_comparison.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            +simulation_results=[{params.results}] \
            +labels=[{params.labels}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_equinoctial_comparison:
    """The three schemes' modified equinoctial differences overlaid on one axes.

    The equinoctial counterpart of ``plot_weighting_sensitivity_rsw_comparison``:
    the same three departures from the kernel ephemeris, drawn in the
    orbit-averaged elements.  ``DifferencedDependentVariablesPerResult``
    differences the two saved equinoctial states inside every result, so each
    scheme contributes one line per panel.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_equinoctial_difference_comparison.yaml"
        ),
        simulation_results=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/equinoctial_difference_comparison/weighting_sensitivity_ground_based_equinoctial_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/equinoctial_difference_comparison/weighting_sensitivity_ground_based_equinoctial_difference_comparison.fig",

    params:
        config_name="weighting_sensitivity_ground_based/fig_equinoctial_difference_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/equinoctial_difference_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_ground_based_equinoctial_difference_comparison.pdf",
        results=",".join(
            f"{_ground_based_scheme_folder(scheme)}/final_iteration_simulation_results.tudat"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/plot_equinoctial_difference_comparison.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            +simulation_results=[{params.results}] \
            +labels=[{params.labels}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_ground_based_formal_errors_rsw_comparison:
    """The three schemes' propagated formal errors overlaid, one curve per panel.

    The per-scheme RSW figures show how far each fit's trajectory sits from the
    kernel ephemeris; this one shows how well each fit is *determined*, which is
    the other half of the sensitivity question.  The three curves in each panel
    are the 1-sigma formal errors in the radial, along-track and cross-track
    directions, so a scheme that leaves the ephemeris less constrained shows up
    as a higher curve.

    The archives come from ``propagate_weighting_sensitivity_covariance``, one
    per scheme.  A scheme whose fit diverged has no archive; the script drops it
    and its label, so the remaining curves stay correctly labelled.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_formal_errors_rsw_comparison.yaml"
        ),
        formal_errors=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/propagated_formal_errors.npz",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/formal_errors_rsw_comparison/weighting_sensitivity_ground_based_formal_errors_rsw_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/formal_errors_rsw_comparison/weighting_sensitivity_ground_based_formal_errors_rsw_comparison.fig",

    params:
        config_name="weighting_sensitivity_ground_based/fig_formal_errors_rsw_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/formal_errors_rsw_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_ground_based_formal_errors_rsw_comparison.pdf",
        archives=",".join(
            f"{_ground_based_scheme_folder(scheme)}/propagated_formal_errors.npz"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/plot_formal_errors_rsw_comparison.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            +formal_errors=[{params.archives}] \
            +labels=[{params.labels}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_ground_based_error_ratio_comparison:
    """The three schemes' true-to-formal error ratios overlaid, one curve per panel.

    The formal-error comparison shows how large each scheme's uncertainty is;
    this one shows whether that uncertainty is *honest*.  The true error is the
    fitted trajectory minus the kernel ephemeris, the formal error is the
    propagated 1-sigma uncertainty, and their ratio is near one when the
    covariance describes the real error.  Overlaying the three schemes shows
    whether the weighting choice changes that agreement.

    The archives come from ``propagate_weighting_sensitivity_covariance``, one
    per scheme, and carry both halves of the ratio.  A scheme whose fit diverged
    has no archive; the script drops it and its label, so the remaining curves
    stay correctly labelled.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_error_ratio_comparison.yaml"
        ),
        formal_errors=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/propagated_formal_errors.npz",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/error_ratio_comparison/weighting_sensitivity_ground_based_error_ratio_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/error_ratio_comparison/weighting_sensitivity_ground_based_error_ratio_comparison.fig",

    params:
        config_name="weighting_sensitivity_ground_based/fig_error_ratio_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/error_ratio_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_ground_based_error_ratio_comparison.pdf",
        archives=",".join(
            f"{_ground_based_scheme_folder(scheme)}/propagated_formal_errors.npz"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/plot_error_ratio_comparison.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            +formal_errors=[{params.archives}] \
            +labels=[{params.labels}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_weights_comparison:
    """The 1σ each scheme assigned, one series per scheme, with its distribution.

    The comparison figures above compare the schemes' *fits*; this one shows the
    quantity the fits inherit.  The left column is the scheme's resolution - a
    per-file scheme's points form bands one file wide, a per-timeframe scheme's
    one night wide - and the right column is how the sigma distributions differ.
    The weights are read from each scheme's filtered collection, so they are the
    ones the fit used rather than a recomputation.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_ground_based/fig_weights_comparison.yaml"
        ),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_ground_based_weights_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_ground_based_weights_comparison.fig",

    params:
        config_name="weighting_sensitivity_ground_based/fig_weights_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/weights_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_ground_based_weights_comparison.pdf",
        # One ``label=path`` override per scheme, in the order the figure draws
        # them.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        collections=[
            f"+collections.{scheme}={_ground_based_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/plot_weights_comparison.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            standard_frame={input.standard_frame} \
            +labels=[{params.labels}] \
            {params.collections} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule write_weighting_sensitivity_ground_based:
    """Residual RMS, reduced chi-squared, mean residual and Ljung-Box per scheme.

    The table scores only the ground-based observations: the Gaia and Voyager 2
    sets keep the fixed weighting the final ephemeris uses, so they are identical
    across the three fits and would only dilute the comparison.

    The Ljung-Box statistic is computed on the whitened residuals.  Every
    ground-based scheme weights each axis independently, so for this table the
    whitened and marginal series coincide.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/weighting_sensitivity_ground_based/table_weighting_sensitivity_ground_based.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_ground_based/write_weighting_sensitivity_ground_based.yaml"),
        observations=f"{COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        # One LaTeX file per style the table config names (booktabs and aa).
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based/"
        f"weighting_sensitivity_ground_based_booktabs.tex",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based/"
        f"weighting_sensitivity_ground_based_aa.tex",

    params:
        config_name="weighting_sensitivity_ground_based/write_weighting_sensitivity_ground_based",
        folder=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based",
        table_config="conf/weighting_sensitivity_ground_based/table_weighting_sensitivity_ground_based.yaml",
        output_name="weighting_sensitivity_ground_based",
        # One ``label=path`` override per scheme, in the row order the table
        # shows.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_ground_based_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_ground_based_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based/"
        f"weighting_sensitivity_ground_based.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            output_name={params.output_name} \
            {params.outputs} \
            {params.collections} \
            > {log} 2>&1
        """


rule write_weights_by_source:
    """The sigmas one weighting scheme assigned, one row per ground-based source.

    The tabular counterpart of the weight figures: what the scheme actually
    weighted each source by, before any fit is compared.  ``N_w`` is the number
    of distinct sigmas the scheme assigned in the source, which is what separates
    a per-file scheme from a per-timeframe one.  ``chi2/nu`` and ``Q_20`` score
    the fit's residuals against those sigmas, so the table says both what the
    scheme weighted and whether the weights were honest.

    The weights are read from the scheme's filtered collection, so they are the
    ones the fit used rather than a recomputation.
    """

    input:
        # The shared fragment the table config's ``defaults`` list pulls in is
        # declared separately, because the loader that resolves that list is not
        # the Hydra composer, so hydra_dependencies() below does not see it.
        "conf/weighting_sensitivity_ground_based/_weights_by_source.yaml",
        "conf/tables/_source_labels.yaml",
        # The table config itself is named by a plain key for the same reason.
        table_config=lambda wildcards: (
            f"conf/weighting_sensitivity_ground_based/"
            f"table_weights_by_source_{wildcards.scheme}.yaml"
        ),
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_ground_based/write_weights_by_source.yaml"),
        estimation_output=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",
        observations=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_by_source_{{scheme}}/"
        f"weights_by_source_{{scheme}}.csv",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_by_source_{{scheme}}/"
        f"weights_by_source_{{scheme}}.md",
        # One LaTeX file per style the table config names (booktabs and aa).
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_by_source_{{scheme}}/"
        f"weights_by_source_{{scheme}}_booktabs.tex",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_by_source_{{scheme}}/"
        f"weights_by_source_{{scheme}}_aa.tex",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_ground_based/write_weights_by_source",
        folder=lambda wildcards: (
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/"
            f"weights_by_source_{wildcards.scheme}"
        ),
        table_config=lambda wildcards: (
            f"conf/weighting_sensitivity_ground_based/"
            f"table_weights_by_source_{wildcards.scheme}.yaml"
        ),
        output_name=lambda wildcards: f"weights_by_source_{wildcards.scheme}",

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_by_source_{{scheme}}/"
        f"weights_by_source_{{scheme}}.log",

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


rule write_weights_overview:
    """The sigmas each weighting scheme assigned, one row per scheme.

    The reduction of the three per-scheme tables: the same statistics pooled over
    every ground-based source, so the schemes can be read against each other in
    one place.  This is the table that answers the chapter's question directly -
    how much the choice of scheme moves the weights - before any fit is compared.
    ``chi2/nu`` and ``Q_20`` are the scores that say whether the sigmas were
    honest, which is the other half of the question.
    """

    input:
        "conf/weighting_sensitivity_ground_based/table_weights_overview.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_ground_based/write_weights_overview.yaml"),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_overview/"
        f"weights_overview.csv",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_overview/"
        f"weights_overview.md",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_overview/"
        f"weights_overview_booktabs.tex",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_overview/"
        f"weights_overview_aa.tex",

    params:
        config_name="weighting_sensitivity_ground_based/write_weights_overview",
        folder=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_overview",
        table_config="conf/weighting_sensitivity_ground_based/table_weights_overview.yaml",
        output_name="weights_overview",
        # One ``label=path`` override per scheme, in the row order the table
        # shows.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_ground_based_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_ground_based_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_overview/"
        f"weights_overview.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            standard_frame={input.standard_frame} \
            output_name={params.output_name} \
            {params.outputs} \
            {params.collections} \
            > {log} 2>&1
        """


rule write_weighting_sensitivity_ground_based_calibration:
    """Chi-squared calibration of each scheme: RMS(z), both tail probabilities.

    The companion to ``write_weighting_sensitivity_ground_based``.  That table reports
    how well each scheme fitted; this one reports whether the sigmas each scheme
    assigned are honest, which is a different question.  The two tail
    probabilities are the lower and upper tails of the chi-squared distribution
    with ``2N - p`` degrees of freedom evaluated at the observed statistic, so a
    small lower tail is evidence that the assigned sigmas are too large.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/weighting_sensitivity_ground_based/table_weighting_sensitivity_ground_based_calibration.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_ground_based/write_weighting_sensitivity_ground_based_calibration.yaml"),
        observations=f"{COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        # The script always writes the CSV and the Markdown, plus one LaTeX file
        # per style the table config names (booktabs and aa).  An undeclared
        # output is invisible to Snakemake and can go stale.
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based_calibration/"
        f"weighting_sensitivity_ground_based_calibration.csv",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based_calibration/"
        f"weighting_sensitivity_ground_based_calibration.md",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based_calibration/"
        f"weighting_sensitivity_ground_based_calibration_booktabs.tex",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based_calibration/"
        f"weighting_sensitivity_ground_based_calibration_aa.tex",

    params:
        config_name="weighting_sensitivity_ground_based/write_weighting_sensitivity_ground_based_calibration",
        folder=f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based_calibration",
        table_config="conf/weighting_sensitivity_ground_based/table_weighting_sensitivity_ground_based_calibration.yaml",
        output_name="weighting_sensitivity_ground_based_calibration",
        # One ``label=path`` override per scheme, in the row order the table
        # shows.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_ground_based_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_ground_based_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],

    log:
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based_calibration/"
        f"weighting_sensitivity_ground_based_calibration.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            output_name={params.output_name} \
            {params.outputs} \
            {params.collections} \
            > {log} 2>&1
        """


rule all_weighting_sensitivity_ground_based:
    input:
        expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/estimation_log.log",
            scheme=list(SCHEMES),
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/{{figure}}/"
            f"weighting_sensitivity_ground_based_{{figure}}_{{scheme}}.pdf",
            scheme=list(SCHEMES),
            figure=SCHEME_FIGURES,
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/{{scheme}}/figures/{{figure}}/"
            f"weighting_sensitivity_ground_based_{{figure}}_{{scheme}}.fig",
            scheme=list(SCHEMES),
            figure=SCHEME_FIGURES,
        ),
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/normalized_residuals_comparison/"
        f"weighting_sensitivity_ground_based_normalized_residuals_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/normalized_residuals_comparison/"
        f"weighting_sensitivity_ground_based_normalized_residuals_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/rsw_difference_comparison/"
        f"weighting_sensitivity_ground_based_rsw_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/rsw_difference_comparison/"
        f"weighting_sensitivity_ground_based_rsw_difference_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/equinoctial_difference_comparison/"
        f"weighting_sensitivity_ground_based_equinoctial_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/equinoctial_difference_comparison/"
        f"weighting_sensitivity_ground_based_equinoctial_difference_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/formal_errors_rsw_comparison/"
        f"weighting_sensitivity_ground_based_formal_errors_rsw_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/formal_errors_rsw_comparison/"
        f"weighting_sensitivity_ground_based_formal_errors_rsw_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/error_ratio_comparison/"
        f"weighting_sensitivity_ground_based_error_ratio_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/error_ratio_comparison/"
        f"weighting_sensitivity_ground_based_error_ratio_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_ground_based_weights_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_ground_based_weights_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_ground_based_mahalanobis_residuals_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_ground_based_mahalanobis_residuals_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_ground_based_whitened_residual_scatter_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_ground_based_whitened_residual_scatter_comparison.fig",
        expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based/"
            f"weighting_sensitivity_ground_based_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weighting_sensitivity_ground_based_calibration/"
            f"weighting_sensitivity_ground_based_calibration_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_by_source_{{scheme}}/"
            f"weights_by_source_{{scheme}}_{{style}}.tex",
            scheme=list(SCHEMES),
            style=TABLE_STYLES,
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_by_source_{{scheme}}/"
            f"weights_by_source_{{scheme}}.md",
            scheme=list(SCHEMES),
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_overview/"
            f"weights_overview_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        f"{WEIGHTING_SENSITIVITY_GROUND_BASED_FOLDER}/tables/weights_overview/"
        f"weights_overview.md",
