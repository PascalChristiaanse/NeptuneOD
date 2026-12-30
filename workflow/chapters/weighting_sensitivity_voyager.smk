""" Weighting sensitivity (Voyager 2) workflow

Ask whether the choice of Voyager 2 weighting scheme changes the Triton
ephemeris.

The chapter fits the same simplified dynamical model eight times, once per
Voyager 2 weighting scheme, and reports how the solutions differ.  The schemes
fall into four families.

The residual-derived schemes, which the ground-based study also tests:

``id``
    Per file: one sigma for the whole Voyager 2 set, from its residual RMS.
``timeframe``
    Per timeframe: one sigma per spacecraft-timeframe, descaled by ``sqrt(n_t)``.
``hybrid_geometric_v2``
    Scaled hybrid geometric: the per-file and per-timeframe sigmas combined
    geometrically.

The fixed schemes, which keep the final ephemeris' pre/post-encounter structure
and scale it:

``fixed_0p5``, ``fixed_1p0``, ``fixed_1p5``
    Fixed 1" pre-encounter and 4" post-encounter sigmas, multiplied by 0.5, 1.0
    and 1.5.  ``fixed_1p0`` is the final ephemeris' own weighting, so it is the
    baseline the other two are read against.

The component scheme, which is the Voyager 2 counterpart of the Gaia study's
``fixed_alac_components``:

``fixed_components``
    Fixed RA/Dec sigmas split into random (within a tracking pass) and systematic
    (pass to pass) components.  The systematic part correlates every pair of
    observations in a pass, so the scheme applies a full per-pass weight matrix
    rather than one sigma per axis.  The sigmas are measured from the final
    ephemeris' postfit residuals, so this scheme changes the scale as well as the
    structure: its quadrature totals are 0.654" in RA and 0.306" in Dec, against
    the nominal 1".

The reported scheme, which is the only one whose sigmas come from outside the
pipeline:

``reported``
    The per-observation uncertainty the Jacobson (1991) table publishes, carried
    into the standard frame by ``VoyagerSource`` and inverted directly.  It is
    the only scheme that asks what the paper thinks its own errors are rather
    than what the residuals say they are, and the only one whose sigma varies
    from observation to observation within a section: 1.14-14.2" in RA and
    1.04-5.36" in Dec over the whole table, against the fixed schemes' two
    levels.

The ground-based and Gaia observations keep the weighting the final ephemeris
uses, so they are identical across the eight fits and cannot contribute to the
differences.  That is what makes the study a sensitivity analysis of the
*Voyager 2* scheme.

It produces, per scheme:

Figures
    ``normalized_residuals``
        Post-fit normalized residuals, grouped by observatory.
    ``normalized_residuals_by_cluster``
        The same residuals, grouped by the clusters the scheme partitioned the
        data into.  A per-timeframe scheme assigns one sigma per timeframe, so
        this is the figure that shows whether the residuals of one timeframe share
        a scale.
    ``postfit_residuals``
        The same residuals as measured, in arcseconds.  Read with the normalized
        figure it separates how large a residual is from how large it is against
        the weight the scheme chose for it.
    ``mahalanobis_residuals``
        Post-fit Mahalanobis distance per observation, grouped by observatory.
        This is the normalization figure rather than the componentwise
        ``z = r / sigma`` one because ``fixed_components``' weights are
        correlated: dividing by the marginal sigma would leave the within-pass
        correlation in.
    ``whitened_residual_scatter``
        The two whitened residual components of one scheme as a 2-D cloud.  The
        Mahalanobis figure reduces each observation to the length of its whitened
        residual; this one keeps both components, so the shape of the cloud - and
        with it the correlation structure - is visible.
    ``rsw_difference``
        The fitted trajectory minus the kernel Triton ephemeris, decomposed into
        the RSW frame.
    ``equinoctial_difference``
        The same departure expressed as modified equinoctial elements, which is
        the orbit-averaged view of it.
Tables
    ``weighting_sensitivity_voyager``
        Residual RMS, reduced chi-squared, mean normalized residual per component
        and the Ljung-Box statistic, one row per scheme.  The Ljung-Box is
        computed on the whitened residuals, so it stays valid for a scheme whose
        weight matrix is correlated within a tracking pass.
    ``weighting_sensitivity_voyager_calibration``
        The calibration companion: RMS of the whitened residuals, chi-squared,
        reduced chi-squared, the sigma correction factor and the two tail
        probabilities of the chi-squared distribution.  The first table says how
        well each scheme fitted; this one says whether the sigmas it assigned are
        honest, which is a different question - a scheme can fit well and still be
        badly calibrated.
    ``weights_overview``
        The sigmas each scheme assigned, pooled over the Voyager 2 observations,
        one row per scheme: the sigma range per axis, the number of distinct
        sigmas, and the two scores that say whether those sigmas were honest.
        The two tables above compare the fits; this one shows the quantity the
        fits inherit, before any fit is compared.

plus eight figures comparing the schemes:

    ``normalized_residuals_comparison``
        The schemes' normalized residuals, one row per component, each row pairing
        the residuals against epoch with the distribution of the same values.  The
        distribution is how much the weighting choice changes the residual spread.
    ``mahalanobis_residuals_comparison``
        The schemes' Mahalanobis distances overlaid, which is the same question
        asked with the normalization that survives correlated weights.
    ``whitened_residual_scatter_comparison``
        The schemes' whitened residual clouds overlaid, which is the same question
        asked with both components kept, so the correlation structure is visible.
    ``rsw_difference_comparison``
        The schemes' RSW differences overlaid, which is how much the weighting
        choice moves the ephemeris.
    ``equinoctial_difference_comparison``
        The schemes' modified equinoctial differences overlaid, which is the same
        question asked in the orbit-averaged elements.
    ``formal_errors_rsw_comparison``
        The schemes' propagated 1-sigma formal errors overlaid, one curve per
        scheme in each RSW panel, which is how much the weighting choice changes
        how well the ephemeris is determined.
    ``error_ratio_comparison``
        The schemes' true-to-formal error ratios overlaid, one curve per scheme
        in each RSW panel, which is whether the schemes' solutions are as good as
        their own uncertainty budgets claim.
    ``weights_comparison``
        The 1σ each scheme assigned, one series per scheme, with the distribution
        of the same values beside it.  The figures above compare the fits; this
        one shows the quantity the fits inherit, before any fit is compared.

To produce those it implements rules to

1. solve the orbit determination problem once per scheme
2. propagate each fit's covariance over the fitted arc
3. draw the three residual figures, the RSW figure and the equinoctial figure per
   scheme
4. draw the eight comparison figures and write the three tables

The collection is the final ephemeris' own, so the fits see exactly the
observations the reference solution saw.  The dynamics model is the simplified
Jacobson (2009) field with the inner moons folded into Neptune's GM, which is
cheaper than the final ephemeris' point-mass model and isolates the weighting
from the dynamics.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

WEIGHTING_SENSITIVITY_VOYAGER_FOLDER = f"{RESULTS_ROOT}/weighting_sensitivity_voyager"

#: The weighting schemes under test, in the order the table and the comparison
#: figure show them.  The key is the ``weighting_sensitivity_voyager/scheme``
#: config group entry and the value is the label the figures and the table
#: display.
#:
#: The first three are the residual-derived schemes the ground-based study also
#: tests, applied to Voyager 2 instead.  The next three keep the final ephemeris'
#: fixed pre/post-encounter sigmas and scale them, which is how the study asks how
#: much the solution depends on trusting those sigmas.  ``fixed_components`` is
#: the Voyager 2 counterpart of the Gaia study's ``fixed_alac_components``: it
#: splits the sigma into a random (within-pass) and a systematic (pass-to-pass)
#: part, so the systematic part correlates the observations of one tracking pass.
#: ``reported`` inverts the uncertainty the Jacobson (1991) table publishes, which
#: is the only scheme whose sigmas come from the source rather than from the
#: residuals or from a config constant.
#:
#: The labels are passed to Hydra as ``+labels=[...]`` overrides, and Hydra's
#: override grammar cannot carry parentheses or slashes, so they are spelled out
#: in words.  The table config carries the typeset names.
SCHEMES = {
    "id": "Per file",
    "timeframe": "Per timeframe",
    "hybrid_geometric_v2": "Scaled hybrid geometric",
    "fixed_0p5": "Fixed 0.5 sigma",
    "fixed_1p0": "Fixed 1.0 sigma",
    "fixed_1p5": "Fixed 1.5 sigma",
    "fixed_components": "Fixed components",
    "reported": "Reported Jacobson 1991",
}

#: The collection the eight fits consume.  It is the final ephemeris' own, so the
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


def _voyager_scheme_folder(scheme: str) -> str:
    """Return the folder holding one scheme's artifacts."""
    return f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{scheme}"


rule estimate_weighting_sensitivity_voyager:
    """Solve the orbit determination problem for one weighting scheme.

    The scheme is selected with the ``weighting_sensitivity_voyager/scheme`` config group, which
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
            "conf/weighting_sensitivity_voyager/estimation.yaml",
            overrides=["weighting_sensitivity_voyager/scheme=id"],
        ),
        observations=f"{COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        touch(f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat"),
        touch(f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat"),
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_log.log",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/observation_weights.csv",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/outlier_rejection_metadata.json",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/prefit_residuals_observations.tudat",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_voyager/estimation",
        folder=lambda wildcards: _voyager_scheme_folder(wildcards.scheme),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation.log",

    shell:
        """
        {PYTHON} scripts/solve_estimation.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            weighting_sensitivity_voyager/scheme={wildcards.scheme} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_voyager_residuals:
    """Post-fit normalized residuals of one scheme, grouped by observatory.

    The figure reads the estimation output as well as the collection, because the
    estimator's residuals are only in that artifact; the script writes them back
    onto the collection before building the access layer.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_voyager/fig_normalized_residuals.yaml"),
        observations=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/normalized_residuals/"
        f"weighting_sensitivity_voyager_normalized_residuals_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/normalized_residuals/"
        f"weighting_sensitivity_voyager_normalized_residuals_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_voyager/fig_normalized_residuals",
        folder=lambda wildcards: f"{_voyager_scheme_folder(wildcards.scheme)}/figures/normalized_residuals",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: f"weighting_sensitivity_voyager_normalized_residuals_{wildcards.scheme}.pdf",

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/plot_normalized_residuals.log",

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


rule plot_weighting_sensitivity_voyager_postfit_residuals:
    """Post-fit residuals of one scheme in arcseconds, grouped by observatory.

    ``plot_weighting_sensitivity_voyager_residuals`` divides each residual by the
    sigma the scheme assigned; this figure draws it as measured.  Read together
    they separate how large a residual is from how large it is against the weight
    the scheme chose for it, which is what the study varies.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_postfit_residuals.yaml"
        ),
        observations=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/postfit_residuals/"
        f"weighting_sensitivity_voyager_postfit_residuals_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/postfit_residuals/"
        f"weighting_sensitivity_voyager_postfit_residuals_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_voyager/fig_postfit_residuals",
        folder=lambda wildcards: (
            f"{_voyager_scheme_folder(wildcards.scheme)}/figures/postfit_residuals"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"weighting_sensitivity_voyager_postfit_residuals_{wildcards.scheme}.pdf"
        ),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/plot_postfit_residuals.log",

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


rule plot_weighting_sensitivity_voyager_residuals_by_cluster:
    """Post-fit normalized residuals of one scheme, grouped by its clustering.

    The cluster columns come from the scheme's own weights report, which the
    script joins onto the standard frame.  A scheme that reports no cluster
    identifier (``id`` weights one sigma per file) falls back to the dataset,
    which is the unit it actually partitions on.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_normalized_residuals_by_cluster.yaml"
        ),
        observations=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",
        weights_report=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/observation_weights.csv",

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/normalized_residuals_by_cluster/"
        f"weighting_sensitivity_voyager_normalized_residuals_by_cluster_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/normalized_residuals_by_cluster/"
        f"weighting_sensitivity_voyager_normalized_residuals_by_cluster_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_voyager/fig_normalized_residuals_by_cluster",
        folder=lambda wildcards: (
            f"{_voyager_scheme_folder(wildcards.scheme)}/figures/normalized_residuals_by_cluster"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: f"weighting_sensitivity_voyager_normalized_residuals_by_cluster_{wildcards.scheme}.pdf",

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/plot_normalized_residuals_by_cluster.log",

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


rule plot_weighting_sensitivity_voyager_mahalanobis:
    """Post-fit Mahalanobis distance of one scheme, grouped by observatory.

    The figure reads the estimation output as well as the collection, because the
    estimator's residuals are only in that artifact; the script writes them back
    onto the collection before building the access layer.

    This is the normalization figure for the schemes whose weights are
    correlated.  ``fixed_components`` keeps the random (within-pass) and
    systematic (pass-to-pass) sigmas apart, so the systematic part couples every
    pair of observations in a tracking pass; dividing each residual by its own
    marginal sigma would leave that correlation in.  The figure config sets
    ``basis: canonical`` because Voyager 2 records no scan angle.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_mahalanobis_residuals.yaml"
        ),
        observations=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/mahalanobis_residuals/"
        f"weighting_sensitivity_voyager_mahalanobis_residuals_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/mahalanobis_residuals/"
        f"weighting_sensitivity_voyager_mahalanobis_residuals_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_voyager/fig_mahalanobis_residuals",
        folder=lambda wildcards: (
            f"{_voyager_scheme_folder(wildcards.scheme)}/figures/mahalanobis_residuals"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"weighting_sensitivity_voyager_mahalanobis_residuals_{wildcards.scheme}.pdf"
        ),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/plot_mahalanobis_residuals.log",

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


rule plot_weighting_sensitivity_voyager_whitened_scatter:
    """The two whitened residual components of one scheme, as a 2-D cloud.

    The Mahalanobis figure reduces each observation to one number, the length of
    its whitened residual; this one keeps both components, so the *shape* of the
    cloud is visible.  A correctly weighted solution forms a unit-variance circle
    centred on the origin, and a scheme that assigns correlated weights - such as
    ``fixed_components``, whose systematic part couples every pair of observations
    in a tracking pass - produces an elongated cloud instead.

    The figure reads the estimation output as well as the collection, because the
    estimator's residuals are only in that artifact; the script writes them back
    onto the collection before building the access layer.  The config sets
    ``basis: canonical`` because Voyager 2 records no scan angle.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_whitened_residual_scatter.yaml"
        ),
        observations=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/whitened_residual_scatter/"
        f"weighting_sensitivity_voyager_whitened_residual_scatter_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/whitened_residual_scatter/"
        f"weighting_sensitivity_voyager_whitened_residual_scatter_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_voyager/fig_whitened_residual_scatter",
        folder=lambda wildcards: (
            f"{_voyager_scheme_folder(wildcards.scheme)}/figures/whitened_residual_scatter"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"weighting_sensitivity_voyager_whitened_residual_scatter_{wildcards.scheme}.pdf"
        ),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/plot_whitened_residual_scatter.log",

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


rule plot_weighting_sensitivity_voyager_rsw:
    """RSW difference of one scheme's fitted trajectory w.r.t. the kernel values.

    The figure reads the final-iteration trajectory the estimation stage saved,
    so it needs no propagation rule of its own.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_voyager/fig_rsw_difference.yaml"),
        simulation_result=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/rsw_difference/"
        f"weighting_sensitivity_voyager_rsw_difference_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/rsw_difference/"
        f"weighting_sensitivity_voyager_rsw_difference_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_voyager/fig_rsw_difference",
        folder=lambda wildcards: f"{_voyager_scheme_folder(wildcards.scheme)}/figures/rsw_difference",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: f"weighting_sensitivity_voyager_rsw_difference_{wildcards.scheme}.pdf",

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/plot_rsw_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_voyager_equinoctial:
    """Modified equinoctial difference of one scheme's fit w.r.t. the kernel values.

    The equinoctial counterpart of ``plot_weighting_sensitivity_voyager_rsw``:
    the same departure from the kernel ephemeris, expressed in the orbit-averaged
    elements instead of the local RSW frame.  The figure reads the
    final-iteration trajectory the estimation stage saved, so it needs no
    propagation rule of its own.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_equinoctial_difference.yaml"
        ),
        simulation_result=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/equinoctial_difference/"
        f"weighting_sensitivity_voyager_equinoctial_difference_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/equinoctial_difference/"
        f"weighting_sensitivity_voyager_equinoctial_difference_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_voyager/fig_equinoctial_difference",
        folder=lambda wildcards: (
            f"{_voyager_scheme_folder(wildcards.scheme)}/figures/equinoctial_difference"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"weighting_sensitivity_voyager_equinoctial_difference_{wildcards.scheme}.pdf"
        ),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/plot_equinoctial_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule propagate_weighting_sensitivity_voyager_covariance:
    """Propagate one scheme's fitted covariance over the fitted arc.

    The stage rebuilds the state transition interface from the variational
    results the estimation output carries, so it runs in a fresh process and does
    not need the estimator that produced the fit.

    The archive it writes is what the formal-error and true-to-formal figures
    read.  It is written next to the fit rather than into the stage's own run
    directory, so each scheme's archive sits with the artifacts it describes;
    ``output_file`` is what moves it there.

    ``touch()`` on the archive because a diverged fit has no covariance to
    propagate: the stage logs the reason and writes nothing, and the comparison
    figures drop the missing archive instead of failing.
    """

    input:
        script=python_dependencies("scripts/propagate_covariance.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/calc_propagate_covariance.yaml"
        ),
        estimation_output=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",
        simulation_result=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",

    output:
        touch(f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/propagated_formal_errors.npz"),

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_voyager/calc_propagate_covariance",
        folder=lambda wildcards: f"{_voyager_scheme_folder(wildcards.scheme)}/propagate_covariance",
        # Relative to the run directory, so the archive lands next to the fit
        # rather than in the stage's own folder.
        output_file="../propagated_formal_errors.npz",

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/propagate_covariance.log",

    shell:
        """
        {PYTHON} scripts/propagate_covariance.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            weighting_sensitivity_voyager/scheme={wildcards.scheme} \
            estimation_output={input.estimation_output} \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_voyager_residuals_comparison:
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
            "conf/weighting_sensitivity_voyager/fig_normalized_residuals_comparison.yaml"
        ),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/normalized_residuals_comparison/weighting_sensitivity_voyager_normalized_residuals_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/normalized_residuals_comparison/weighting_sensitivity_voyager_normalized_residuals_comparison.fig",

    params:
        config_name="weighting_sensitivity_voyager/fig_normalized_residuals_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/normalized_residuals_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_voyager_normalized_residuals_comparison.pdf",
        # One ``label=path`` override per scheme, in the order the figure draws
        # them.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mappings are built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_voyager_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_voyager_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/plot_normalized_residuals_comparison.log",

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


rule plot_weighting_sensitivity_voyager_mahalanobis_comparison:
    """The eight schemes' post-fit Mahalanobis distances overlaid on one axes.

    The per-scheme figures show how each scheme's calibration looks; this one
    shows whether the schemes disagree, which is the question the study asks.
    Each fit rejected a different set of rows, so each has its own filtered
    collection and the rule passes one per scheme.

    The distance is invariant to the whitening factor, so the overlay compares
    the weight matrices the schemes applied and nothing else.  It is the
    normalization figure rather than the componentwise ``z = r / sigma`` one
    because ``fixed_components``' weights are correlated: dividing by the
    marginal sigma would leave the within-pass correlation in.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_mahalanobis_residuals_comparison.yaml"
        ),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_voyager_mahalanobis_residuals_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_voyager_mahalanobis_residuals_comparison.fig",

    params:
        config_name="weighting_sensitivity_voyager/fig_mahalanobis_residuals_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/mahalanobis_residuals_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_voyager_mahalanobis_residuals_comparison.pdf",
        # One ``label=path`` override per scheme, in the order the figure draws
        # them.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mappings are built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_voyager_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_voyager_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/plot_mahalanobis_residuals_comparison.log",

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


rule plot_weighting_sensitivity_voyager_whitened_scatter_comparison:
    """The eight schemes' whitened residual clouds overlaid on one axes.

    The per-scheme figures show how each scheme's calibration looks; this one
    shows whether the schemes disagree, which is the question the study asks.
    Each fit rejected a different set of rows, so each has its own filtered
    collection and the rule passes one per scheme.

    The cloud is the correlation structure the one-dimensional Mahalanobis
    distance hides: a scheme that assigns correlated weights produces an
    elongated cloud along the whitened axes, while a scheme that assigns
    independent sigmas produces a circular one.  Both are unit-variance when the
    weights are right, so the shape is the extra information.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_whitened_residual_scatter_comparison.yaml"
        ),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_voyager_whitened_residual_scatter_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_voyager_whitened_residual_scatter_comparison.fig",

    params:
        config_name="weighting_sensitivity_voyager/fig_whitened_residual_scatter_comparison",
        folder=(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/whitened_residual_scatter_comparison"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_voyager_whitened_residual_scatter_comparison.pdf",
        # One ``label=path`` override per scheme, in the order the figure draws
        # them.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mappings are built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_voyager_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_voyager_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/plot_whitened_scatter_comparison.log",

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


rule plot_weighting_sensitivity_voyager_rsw_comparison:
    """The three schemes' RSW differences overlaid on one axes.

    ``relative_position(Triton Spice, Triton)`` is already "kernel minus fitted",
    so the overlay is the three kernel differences; subtracting them again would
    be second-order and is not what the study asks.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_rsw_difference_comparison.yaml"
        ),
        simulation_results=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/rsw_difference_comparison/weighting_sensitivity_voyager_rsw_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/rsw_difference_comparison/weighting_sensitivity_voyager_rsw_difference_comparison.fig",

    params:
        config_name="weighting_sensitivity_voyager/fig_rsw_difference_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/rsw_difference_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_voyager_rsw_difference_comparison.pdf",
        results=",".join(
            f"{_voyager_scheme_folder(scheme)}/final_iteration_simulation_results.tudat"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/plot_rsw_difference_comparison.log",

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


rule plot_weighting_sensitivity_voyager_equinoctial_comparison:
    """The schemes' modified equinoctial differences overlaid on one axes.

    The equinoctial counterpart of
    ``plot_weighting_sensitivity_voyager_rsw_comparison``: the same departures
    from the kernel ephemeris, drawn in the orbit-averaged elements.
    ``DifferencedDependentVariablesPerResult`` differences the two saved
    equinoctial states inside every result, so each scheme contributes one line
    per panel.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_equinoctial_difference_comparison.yaml"
        ),
        simulation_results=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/equinoctial_difference_comparison/weighting_sensitivity_voyager_equinoctial_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/equinoctial_difference_comparison/weighting_sensitivity_voyager_equinoctial_difference_comparison.fig",

    params:
        config_name="weighting_sensitivity_voyager/fig_equinoctial_difference_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/equinoctial_difference_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_voyager_equinoctial_difference_comparison.pdf",
        results=",".join(
            f"{_voyager_scheme_folder(scheme)}/final_iteration_simulation_results.tudat"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/plot_equinoctial_difference_comparison.log",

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


rule plot_weighting_sensitivity_voyager_formal_errors_rsw_comparison:
    """The schemes' propagated formal errors overlaid, one curve per panel.

    The per-scheme RSW figures show how far each fit's trajectory sits from the
    kernel ephemeris; this one shows how well each fit is *determined*, which is
    the other half of the sensitivity question.  The three curves in each panel
    are the 1-sigma formal errors in the radial, along-track and cross-track
    directions, so a scheme that leaves the ephemeris less constrained shows up
    as a higher curve.

    The archives come from ``propagate_weighting_sensitivity_voyager_covariance``,
    one per scheme.  A scheme whose fit diverged has no archive; the script drops
    it and its label, so the remaining curves stay correctly labelled.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_formal_errors_rsw_comparison.yaml"
        ),
        formal_errors=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/propagated_formal_errors.npz",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/formal_errors_rsw_comparison/"
        f"weighting_sensitivity_voyager_formal_errors_rsw_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/formal_errors_rsw_comparison/"
        f"weighting_sensitivity_voyager_formal_errors_rsw_comparison.fig",

    params:
        config_name="weighting_sensitivity_voyager/fig_formal_errors_rsw_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/formal_errors_rsw_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_voyager_formal_errors_rsw_comparison.pdf",
        archives=",".join(
            f"{_voyager_scheme_folder(scheme)}/propagated_formal_errors.npz"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/plot_formal_errors_rsw_comparison.log",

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


rule plot_weighting_sensitivity_voyager_error_ratio_comparison:
    """The schemes' true-to-formal error ratios overlaid, one curve per panel.

    The formal-error comparison shows how large each scheme's uncertainty is;
    this one shows whether that uncertainty is *honest*.  The true error is the
    fitted trajectory minus the kernel ephemeris, the formal error is the
    propagated 1-sigma uncertainty, and their ratio is near one when the
    covariance describes the real error.  Overlaying the schemes shows whether
    the weighting choice changes that agreement.

    The archives come from ``propagate_weighting_sensitivity_voyager_covariance``,
    one per scheme, and carry both halves of the ratio.  A scheme whose fit
    diverged has no archive; the script drops it and its label, so the remaining
    curves stay correctly labelled.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_error_ratio_comparison.yaml"
        ),
        formal_errors=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/propagated_formal_errors.npz",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/error_ratio_comparison/"
        f"weighting_sensitivity_voyager_error_ratio_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/error_ratio_comparison/"
        f"weighting_sensitivity_voyager_error_ratio_comparison.fig",

    params:
        config_name="weighting_sensitivity_voyager/fig_error_ratio_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/error_ratio_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_voyager_error_ratio_comparison.pdf",
        archives=",".join(
            f"{_voyager_scheme_folder(scheme)}/propagated_formal_errors.npz"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/plot_error_ratio_comparison.log",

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


rule plot_weighting_sensitivity_voyager_weights_comparison:
    """The 1σ each scheme assigned, one series per scheme, with its distribution.

    The comparison figures above compare the schemes' *fits*; this one shows the
    quantity the fits inherit.  The left column is the scheme's resolution - a
    per-file scheme's points form bands one file wide, a per-timeframe scheme's
    one tracking pass wide - and the right column is how the sigma distributions
    differ.  The weights are read from each scheme's filtered collection, so they
    are the ones the fit used rather than a recomputation.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_voyager/fig_weights_comparison.yaml"
        ),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_voyager_weights_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_voyager_weights_comparison.fig",

    params:
        config_name="weighting_sensitivity_voyager/fig_weights_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/weights_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_voyager_weights_comparison.pdf",
        # One ``label=path`` override per scheme, in the order the figure draws
        # them.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        collections=[
            f"+collections.{scheme}={_voyager_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/plot_weights_comparison.log",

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


rule write_weighting_sensitivity_voyager:
    """Residual RMS, reduced chi-squared, mean residual and Ljung-Box per scheme.

    The table scores only the Voyager 2 observations: the ground-based and Gaia
    sets keep the fixed weighting the final ephemeris uses, so they are identical
    across the fits and would only dilute the comparison.

    The Ljung-Box statistic is computed on the whitened residuals, so it is valid
    for ``fixed_components``, whose weight matrix correlates every pair of
    observations within a tracking pass.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/weighting_sensitivity_voyager/table_weighting_sensitivity_voyager.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_voyager/write_weighting_sensitivity_voyager.yaml"),
        observations=f"{COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        # The script always writes the CSV and the Markdown, plus one LaTeX file
        # per style the table config names (booktabs and aa).
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager/"
        f"weighting_sensitivity_voyager.csv",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager/"
        f"weighting_sensitivity_voyager.md",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager/"
        f"weighting_sensitivity_voyager_booktabs.tex",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager/"
        f"weighting_sensitivity_voyager_aa.tex",

    params:
        config_name="weighting_sensitivity_voyager/write_weighting_sensitivity_voyager",
        folder=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager",
        table_config="conf/weighting_sensitivity_voyager/table_weighting_sensitivity_voyager.yaml",
        output_name="weighting_sensitivity_voyager",
        # One ``label=path`` override per scheme, in the row order the table
        # shows.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_voyager_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_voyager_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager/"
        f"weighting_sensitivity_voyager.log",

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


rule write_weighting_sensitivity_voyager_calibration:
    """Chi-squared calibration of each scheme: RMS(z), both tail probabilities.

    The companion to ``write_weighting_sensitivity_voyager``.  That table
    reports how well each scheme fitted; this one reports whether the sigmas each
    scheme assigned are honest, which is a different question.  The two tail
    probabilities are the lower and upper tails of the chi-squared distribution
    with ``2N - p`` degrees of freedom evaluated at the observed statistic, so a
    small lower tail is evidence that the assigned sigmas are too large.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/weighting_sensitivity_voyager/table_weighting_sensitivity_voyager_calibration.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_voyager/write_weighting_sensitivity_voyager_calibration.yaml"),
        observations=f"{COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        # The script always writes the CSV and the Markdown, plus one LaTeX file
        # per style the table config names (booktabs and aa).  An undeclared
        # output is invisible to Snakemake and can go stale.
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_calibration/"
        f"weighting_sensitivity_voyager_calibration.csv",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_calibration/"
        f"weighting_sensitivity_voyager_calibration.md",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_calibration/"
        f"weighting_sensitivity_voyager_calibration_booktabs.tex",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_calibration/"
        f"weighting_sensitivity_voyager_calibration_aa.tex",

    params:
        config_name="weighting_sensitivity_voyager/write_weighting_sensitivity_voyager_calibration",
        folder=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_calibration",
        table_config="conf/weighting_sensitivity_voyager/table_weighting_sensitivity_voyager_calibration.yaml",
        output_name="weighting_sensitivity_voyager_calibration",
        # One ``label=path`` override per scheme, in the row order the table
        # shows.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_voyager_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_voyager_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_calibration/"
        f"weighting_sensitivity_voyager_calibration.log",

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


rule write_weighting_sensitivity_voyager_weights_overview:
    """The sigmas each Voyager 2 weighting scheme assigned, one row per scheme.

    The reduction of the per-scheme weight figures: the same statistics pooled
    over the Voyager 2 observations, so the eight schemes can be read against
    each other in one place.  This is the table that answers the chapter's
    question directly - how much the choice of scheme moves the weights - before
    any fit is compared.  ``chi2/nu`` and ``Q_20`` are the scores that say
    whether the sigmas were honest, which is the other half of the question.

    The rule name is prefixed because ``write_weights_overview`` is already taken
    by the ground-based chapter, and rule names are global across the included
    chapters.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/weighting_sensitivity_voyager/table_weighting_sensitivity_voyager_weights_overview.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_voyager/write_weighting_sensitivity_voyager_weights_overview.yaml"),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        # The script always writes the CSV and the Markdown, plus one LaTeX file
        # per style the table config names (booktabs and aa).  An undeclared
        # output is invisible to Snakemake and can go stale.
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_weights_overview/"
        f"weighting_sensitivity_voyager_weights_overview.csv",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_weights_overview/"
        f"weighting_sensitivity_voyager_weights_overview.md",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_weights_overview/"
        f"weighting_sensitivity_voyager_weights_overview_booktabs.tex",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_weights_overview/"
        f"weighting_sensitivity_voyager_weights_overview_aa.tex",

    params:
        config_name="weighting_sensitivity_voyager/write_weighting_sensitivity_voyager_weights_overview",
        folder=f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_weights_overview",
        table_config="conf/weighting_sensitivity_voyager/table_weighting_sensitivity_voyager_weights_overview.yaml",
        output_name="weighting_sensitivity_voyager_weights_overview",
        # One ``label=path`` override per scheme, in the row order the table
        # shows.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_voyager_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_voyager_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],

    log:
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_weights_overview/"
        f"weighting_sensitivity_voyager_weights_overview.log",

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


rule all_weighting_sensitivity_voyager:
    input:
        expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/estimation_log.log",
            scheme=list(SCHEMES),
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/{{figure}}/"
            f"weighting_sensitivity_voyager_{{figure}}_{{scheme}}.pdf",
            scheme=list(SCHEMES),
            figure=SCHEME_FIGURES,
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/{{scheme}}/figures/{{figure}}/"
            f"weighting_sensitivity_voyager_{{figure}}_{{scheme}}.fig",
            scheme=list(SCHEMES),
            figure=SCHEME_FIGURES,
        ),
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/normalized_residuals_comparison/"
        f"weighting_sensitivity_voyager_normalized_residuals_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/normalized_residuals_comparison/"
        f"weighting_sensitivity_voyager_normalized_residuals_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_voyager_mahalanobis_residuals_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_voyager_mahalanobis_residuals_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_voyager_whitened_residual_scatter_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_voyager_whitened_residual_scatter_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/rsw_difference_comparison/"
        f"weighting_sensitivity_voyager_rsw_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/rsw_difference_comparison/"
        f"weighting_sensitivity_voyager_rsw_difference_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/equinoctial_difference_comparison/"
        f"weighting_sensitivity_voyager_equinoctial_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/equinoctial_difference_comparison/"
        f"weighting_sensitivity_voyager_equinoctial_difference_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/formal_errors_rsw_comparison/"
        f"weighting_sensitivity_voyager_formal_errors_rsw_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/formal_errors_rsw_comparison/"
        f"weighting_sensitivity_voyager_formal_errors_rsw_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/error_ratio_comparison/"
        f"weighting_sensitivity_voyager_error_ratio_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/error_ratio_comparison/"
        f"weighting_sensitivity_voyager_error_ratio_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_voyager_weights_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_voyager_weights_comparison.fig",
        expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager/"
            f"weighting_sensitivity_voyager_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_calibration/"
            f"weighting_sensitivity_voyager_calibration_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_weights_overview/"
            f"weighting_sensitivity_voyager_weights_overview_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_weights_overview/"
        f"weighting_sensitivity_voyager_weights_overview.csv",
        f"{WEIGHTING_SENSITIVITY_VOYAGER_FOLDER}/tables/weighting_sensitivity_voyager_weights_overview/"
        f"weighting_sensitivity_voyager_weights_overview.md",
