""" Weighting sensitivity (Gaia) workflow

Ask whether the choice of Gaia weighting scheme changes the Triton ephemeris.

The chapter fits the same simplified dynamical model six times, once per Gaia
weighting scheme, and reports how the solutions differ.  The schemes fall into
three families.

The residual-derived scheme, which the other two studies also test:

``per_set``
    One sigma for the whole Gaia set, from its residual RMS.

The reported and fixed schemes, which ask what the archive and the measured
errors say the sigmas are:

``reported``
    The per-observation uncertainty the Gaia archive publishes, read from the
    standard frame's ``first_uncertainty`` / ``second_uncertainty``.
``fixed_alac``
    Fixed along/across-scan sigmas from the measured scan-frame residual RMS of
    the final-ephemeris solution (9.88 and 134.2 mas).
``fixed_alac_components``
    The final ephemeris' own Gaia weighting: fixed along/across-scan sigmas split
    into random (within-transit) and systematic (transit-to-transit) components.
    This is the baseline the other schemes are read against.

The calibrated schemes, which keep the archive's covariance structure but rescale
it so the fit's chi-squared is right:

``scaled_reported_2p``, ``scaled_reported_4p``
    The archive's covariance, rescaled by one global factor derived from the first
    fit's ``chi2 / nu``.  The two-parameter variant collapses the covariance to
    its two marginal scan-frame sigmas (0.575 mas along scan, 612.45 mas across
    scan) and treats each CCD crossing as independent; the four-parameter variant
    keeps the archive's random and systematic components whole, along with the
    intra-transit correlations between crossings.  Both apply a single global
    factor, because ``chi2 / nu`` supplies a single constraint.

The ground-based and Voyager 2 observations keep the weighting the final
ephemeris uses, so they are identical across the six fits and cannot contribute to
the differences.  That is what makes the study a sensitivity analysis of the
*Gaia* scheme.

The fits rebuild the observation collection rather than loading the saved one.
The Gaia archive's random and systematic covariance blocks live in a process-local
cache that only the collection builder populates, so a collection loaded from
``observations.tudat`` would leave the component-based strategies with nothing to
read and they would silently fall back to the residual-driven weighting.

It produces, per scheme:

Figures
    ``mahalanobis_residuals``
        Post-fit Mahalanobis distance per observation, grouped by observatory.
        This is the normalization figure rather than the componentwise
        ``z = r / sigma`` one because the Gaia weights are correlated: dividing by
        the marginal sigma would leave the intra-transit correlation in.
    ``rsw_difference``
        The fitted trajectory minus the kernel Triton ephemeris, decomposed into
        the RSW frame.
    ``whitened_residual_scatter``
        The two whitened residual components as a 2-D cloud.  The Mahalanobis
        figure reduces each observation to one number; this one keeps both, so
        the shape of the cloud - which is what a correlated weight matrix
        changes - stays visible.
    ``equinoctial_difference``
        The same departure expressed as modified equinoctial elements, which is
        the orbit-averaged view of it.
Tables
    ``weighting_sensitivity_gaia``
        Residual RMS, reduced chi-squared, mean normalized residual per component
        and the Ljung-Box statistic, one row per scheme.
    ``weighting_sensitivity_gaia_calibration``
        The chi-squared and its two tail probabilities, which say whether the
        sigmas each scheme assigned are honest rather than whether it fitted.
    ``weighting_sensitivity_gaia_weights_overview``
        The sigmas each scheme assigned, pooled over the Gaia observations, so
        the schemes can be read against each other before any fit is compared.

plus seven figures comparing the schemes:

    ``mahalanobis_residuals_comparison``
        The schemes' Mahalanobis distances overlaid, which is how much the
        weighting choice changes the residual distribution.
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
    ``whitened_residual_scatter_comparison``
        The schemes' whitened residual clouds overlaid, which is whether the
        weighting choice changes the shape of the residual distribution.
    ``weights_comparison``
        The 1-sigma each scheme assigned, one series per scheme, which is the
        quantity the fits inherit.

To produce those it implements rules to

1. solve the orbit determination problem once per scheme, with the two-pass
   calibration the scaled schemes need
2. propagate each fit's covariance over the fitted arc
3. draw the Mahalanobis, whitened-scatter, RSW and equinoctial figures per scheme
4. draw the seven comparison figures and write the three tables

The dynamics model is the simplified Jacobson (2009) field with the inner moons
folded into Neptune's GM, which is cheaper than the final ephemeris' point-mass
model and isolates the weighting from the dynamics.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

WEIGHTING_SENSITIVITY_GAIA_FOLDER = f"{RESULTS_ROOT}/weighting_sensitivity_gaia"

#: The weighting schemes under test, in the order the table and the comparison
#: figures show them.  The key is the ``weighting_sensitivity_gaia/scheme`` config
#: group entry and the value is the label the figures and the table display.
#:
#: ``fixed_alac_components`` is the final ephemeris' own Gaia weighting, so it is
#: the baseline the others are read against.  The two ``scaled_reported`` entries
#: are the calibrated ones: their configs start from the archive's covariance and
#: the estimation stage derives the factor.
#: The labels are passed to Hydra as ``+labels=[...]`` overrides, and Hydra's
#: override grammar cannot carry parentheses or slashes, so they are spelled out
#: in words.  The table config carries the typeset names.
SCHEMES = {
    "per_set": "Per set",
    "reported": "Reported Gaia archive",
    "fixed_alac": "Fixed AL AC",
    "fixed_alac_components": "Fixed AL AC components",
    # "scaled_reported_2p": "Scaled reported 2p",
    # "scaled_reported_4p": "Scaled reported 4p",
}

#: The collection the fits are compared against.  The fits rebuild their own, but
#: the table and the comparison figures read this one for the provenance columns.
COLLECTION_FOLDER = f"{RESULTS_ROOT}/final_ephemeris/observation_collection"

#: The figures drawn once per scheme.
SCHEME_FIGURES = [
    "mahalanobis_residuals",
    "whitened_residual_scatter",
    "rsw_difference",
    "equinoctial_difference",
]


def _gaia_scheme_folder(scheme: str) -> str:
    """Return the folder holding one scheme's artifacts."""
    return f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{scheme}"


rule estimate_weighting_sensitivity_gaia:
    """Solve the orbit determination problem for one Gaia weighting scheme.

    The scheme is selected with the ``weighting_sensitivity_gaia/scheme`` config
    group, which replaces only the Gaia entry and inherits the ground-based and
    Voyager 2 overrides from ``/weighting: voyager_fixed_gaia_fixed_scan``.

    The rule passes the collection's paths as inputs so a rebuild is triggered by
    the same artifacts, but the config sets ``rebuild_collection: true``: the
    component-based strategies need the archive's covariance blocks, which only
    the collection builder caches.

    ``touch()`` on the solution artifacts because a diverged fit writes no
    artifacts at all - it records the divergence in ``estimation_diverged.json``
    instead and the stage still succeeds.  The figure rules read that sidecar and
    publish a placeholder carrying the reason.
    """

    input:
        script=python_dependencies("scripts/solve_estimation.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_gaia/estimation.yaml",
            overrides=["weighting_sensitivity_gaia/scheme=per_set"],
        ),
        observations=f"{COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        touch(f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation_output.tudat"),
        touch(f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat"),
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation_log.log",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/observation_weights.csv",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/outlier_rejection_metadata.json",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/filtered_observations.tudat",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/prefit_residuals_observations.tudat",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_gaia/estimation",
        folder=lambda wildcards: _gaia_scheme_folder(wildcards.scheme),

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation.log",

    shell:
        """
        {PYTHON} scripts/solve_estimation.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            weighting_sensitivity_gaia/scheme={wildcards.scheme} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_gaia_mahalanobis:
    """Post-fit Mahalanobis distance of one scheme, grouped by observatory.

    The figure reads the estimation output as well as the collection, because the
    estimator's residuals are only in that artifact; the script writes them back
    onto the collection before building the access layer.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_gaia/fig_mahalanobis_residuals.yaml"),
        observations=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation_output.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/figures/mahalanobis_residuals/"
        f"weighting_sensitivity_gaia_mahalanobis_residuals_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/figures/mahalanobis_residuals/"
        f"weighting_sensitivity_gaia_mahalanobis_residuals_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_gaia/fig_mahalanobis_residuals",
        folder=lambda wildcards: (
            f"{_gaia_scheme_folder(wildcards.scheme)}/figures/mahalanobis_residuals"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"weighting_sensitivity_gaia_mahalanobis_residuals_{wildcards.scheme}.pdf"
        ),

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/plot_mahalanobis_residuals.log",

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


rule plot_weighting_sensitivity_gaia_whitened_scatter:
    """The two whitened residual components of one scheme, as a 2-D cloud.

    The Mahalanobis figure reduces each observation to one number, the length of
    its whitened residual; this one keeps both components, so the *shape* of the
    cloud is visible.  A correctly weighted solution forms a unit-variance circle
    centred on the origin, and a scheme that assigns correlated weights - such as
    ``fixed_alac_components``, whose systematic part couples every pair of
    observations in a transit - produces an elongated cloud instead.

    The figure reads the estimation output as well as the collection, because the
    estimator's residuals are only in that artifact; the script writes them back
    onto the collection before building the access layer.  The config sets
    ``basis: scan`` because Gaia records a scan angle, which is where its errors
    are physically defined.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_gaia/fig_whitened_residual_scatter.yaml"
        ),
        observations=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_output=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation_output.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/figures/whitened_residual_scatter/"
        f"weighting_sensitivity_gaia_whitened_residual_scatter_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/figures/whitened_residual_scatter/"
        f"weighting_sensitivity_gaia_whitened_residual_scatter_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_gaia/fig_whitened_residual_scatter",
        folder=lambda wildcards: (
            f"{_gaia_scheme_folder(wildcards.scheme)}/figures/whitened_residual_scatter"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"weighting_sensitivity_gaia_whitened_residual_scatter_{wildcards.scheme}.pdf"
        ),

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/plot_whitened_residual_scatter.log",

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


rule plot_weighting_sensitivity_gaia_rsw:
    """RSW difference of one scheme's fitted trajectory w.r.t. the kernel values.

    The figure reads the final-iteration trajectory the estimation stage saved,
    so it needs no propagation rule of its own.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_gaia/fig_rsw_difference.yaml"),
        simulation_result=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/figures/rsw_difference/"
        f"weighting_sensitivity_gaia_rsw_difference_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/figures/rsw_difference/"
        f"weighting_sensitivity_gaia_rsw_difference_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_gaia/fig_rsw_difference",
        folder=lambda wildcards: f"{_gaia_scheme_folder(wildcards.scheme)}/figures/rsw_difference",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"weighting_sensitivity_gaia_rsw_difference_{wildcards.scheme}.pdf"
        ),

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/plot_rsw_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_gaia_equinoctial:
    """Modified equinoctial difference of one scheme's fit w.r.t. the kernel values.

    The equinoctial counterpart of ``plot_weighting_sensitivity_gaia_rsw``: the
    same departure from the kernel ephemeris, expressed in the orbit-averaged
    elements instead of the local RSW frame.  The figure reads the
    final-iteration trajectory the estimation stage saved, so it needs no
    propagation rule of its own.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_gaia/fig_equinoctial_difference.yaml"
        ),
        simulation_result=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/figures/equinoctial_difference/"
        f"weighting_sensitivity_gaia_equinoctial_difference_{{scheme}}.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/figures/equinoctial_difference/"
        f"weighting_sensitivity_gaia_equinoctial_difference_{{scheme}}.fig",

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_gaia/fig_equinoctial_difference",
        folder=lambda wildcards: (
            f"{_gaia_scheme_folder(wildcards.scheme)}/figures/equinoctial_difference"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"weighting_sensitivity_gaia_equinoctial_difference_{wildcards.scheme}.pdf"
        ),

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/plot_equinoctial_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule propagate_weighting_sensitivity_gaia_covariance:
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
            "conf/weighting_sensitivity_gaia/calc_propagate_covariance.yaml"
        ),
        estimation_output=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation_output.tudat",
        simulation_result=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",

    output:
        touch(f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/propagated_formal_errors.npz"),

    wildcard_constraints:
        scheme="|".join(SCHEMES),

    params:
        config_name="weighting_sensitivity_gaia/calc_propagate_covariance",
        folder=lambda wildcards: f"{_gaia_scheme_folder(wildcards.scheme)}/propagate_covariance",
        # Relative to the run directory, so the archive lands next to the fit
        # rather than in the stage's own folder.
        output_file="../propagated_formal_errors.npz",

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/propagate_covariance.log",

    shell:
        """
        {PYTHON} scripts/propagate_covariance.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            weighting_sensitivity_gaia/scheme={wildcards.scheme} \
            estimation_output={input.estimation_output} \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_weighting_sensitivity_gaia_mahalanobis_comparison:
    """The six schemes' post-fit Mahalanobis distances overlaid on one axes.

    The per-scheme figures show how each scheme's calibration looks; this one
    shows whether the schemes disagree, which is the question the study asks.
    Each fit rejected a different set of rows, so each has its own filtered
    collection and the rule passes one per scheme.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_gaia/fig_mahalanobis_residuals_comparison.yaml"
        ),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_gaia_mahalanobis_residuals_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_gaia_mahalanobis_residuals_comparison.fig",

    params:
        config_name="weighting_sensitivity_gaia/fig_mahalanobis_residuals_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/mahalanobis_residuals_comparison",
        # One ``label=path`` override per scheme, in the order the figure draws
        # them.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mappings are built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_gaia_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_gaia_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_gaia_mahalanobis_residuals_comparison.pdf",

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/plot_mahalanobis_residuals_comparison.log",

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


rule plot_weighting_sensitivity_gaia_whitened_scatter_comparison:
    """The six schemes' whitened residual clouds overlaid on one axes.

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
            "conf/weighting_sensitivity_gaia/fig_whitened_residual_scatter_comparison.yaml"
        ),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_gaia_whitened_residual_scatter_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_gaia_whitened_residual_scatter_comparison.fig",

    params:
        config_name="weighting_sensitivity_gaia/fig_whitened_residual_scatter_comparison",
        folder=(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/whitened_residual_scatter_comparison"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_gaia_whitened_residual_scatter_comparison.pdf",
        # One ``label=path`` override per scheme, in the order the figure draws
        # them.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mappings are built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_gaia_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_gaia_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/plot_whitened_residual_scatter_comparison.log",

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


rule plot_weighting_sensitivity_gaia_rsw_comparison:
    """The six schemes' RSW differences overlaid on one axes.

    ``relative_position(Triton Spice, Triton)`` is already "kernel minus fitted",
    so the overlay is the six kernel differences; subtracting them again would be
    second-order and is not what the study asks.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_gaia/fig_rsw_difference_comparison.yaml"
        ),
        simulation_results=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/rsw_difference_comparison/"
        f"weighting_sensitivity_gaia_rsw_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/rsw_difference_comparison/"
        f"weighting_sensitivity_gaia_rsw_difference_comparison.fig",

    params:
        config_name="weighting_sensitivity_gaia/fig_rsw_difference_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/rsw_difference_comparison",
        results=",".join(
            f"{_gaia_scheme_folder(scheme)}/final_iteration_simulation_results.tudat"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_gaia_rsw_difference_comparison.pdf",

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/plot_rsw_difference_comparison.log",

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


rule plot_weighting_sensitivity_gaia_equinoctial_comparison:
    """The six schemes' modified equinoctial differences overlaid on one axes.

    The equinoctial counterpart of ``plot_weighting_sensitivity_gaia_rsw_comparison``:
    the same six departures from the kernel ephemeris, drawn in the
    orbit-averaged elements.  ``DifferencedDependentVariablesPerResult``
    differences the two saved equinoctial states inside every result, so each
    scheme contributes one line per panel.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_gaia/fig_equinoctial_difference_comparison.yaml"
        ),
        simulation_results=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/final_iteration_simulation_results.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/equinoctial_difference_comparison/"
        f"weighting_sensitivity_gaia_equinoctial_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/equinoctial_difference_comparison/"
        f"weighting_sensitivity_gaia_equinoctial_difference_comparison.fig",

    params:
        config_name="weighting_sensitivity_gaia/fig_equinoctial_difference_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/equinoctial_difference_comparison",
        results=",".join(
            f"{_gaia_scheme_folder(scheme)}/final_iteration_simulation_results.tudat"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_gaia_equinoctial_difference_comparison.pdf",

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/plot_equinoctial_difference_comparison.log",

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


rule plot_weighting_sensitivity_gaia_formal_errors_rsw_comparison:
    """The schemes' propagated formal errors overlaid, one curve per panel.

    The per-scheme RSW figures show how far each fit's trajectory sits from the
    kernel ephemeris; this one shows how well each fit is *determined*, which is
    the other half of the sensitivity question.  The three curves in each panel
    are the 1-sigma formal errors in the radial, along-track and cross-track
    directions, so a scheme that leaves the ephemeris less constrained shows up
    as a higher curve.

    The archives come from ``propagate_weighting_sensitivity_gaia_covariance``,
    one per scheme.  A scheme whose fit diverged has no archive; the script drops
    it and its label, so the remaining curves stay correctly labelled.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_gaia/fig_formal_errors_rsw_comparison.yaml"
        ),
        formal_errors=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/propagated_formal_errors.npz",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/formal_errors_rsw_comparison/"
        f"weighting_sensitivity_gaia_formal_errors_rsw_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/formal_errors_rsw_comparison/"
        f"weighting_sensitivity_gaia_formal_errors_rsw_comparison.fig",

    params:
        config_name="weighting_sensitivity_gaia/fig_formal_errors_rsw_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/formal_errors_rsw_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_gaia_formal_errors_rsw_comparison.pdf",
        archives=",".join(
            f"{_gaia_scheme_folder(scheme)}/propagated_formal_errors.npz"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/plot_formal_errors_rsw_comparison.log",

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


rule plot_weighting_sensitivity_gaia_error_ratio_comparison:
    """The schemes' true-to-formal error ratios overlaid, one curve per panel.

    The formal-error comparison shows how large each scheme's uncertainty is;
    this one shows whether that uncertainty is *honest*.  The true error is the
    fitted trajectory minus the kernel ephemeris, the formal error is the
    propagated 1-sigma uncertainty, and their ratio is near one when the
    covariance describes the real error.  Overlaying the schemes shows whether
    the weighting choice changes that agreement.

    The archives come from ``propagate_weighting_sensitivity_gaia_covariance``,
    one per scheme, and carry both halves of the ratio.  A scheme whose fit
    diverged has no archive; the script drops it and its label, so the remaining
    curves stay correctly labelled.
    """

    input:
        script=python_dependencies("scripts/plot_simulation_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_gaia/fig_error_ratio_comparison.yaml"
        ),
        formal_errors=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/propagated_formal_errors.npz",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/error_ratio_comparison/"
        f"weighting_sensitivity_gaia_error_ratio_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/error_ratio_comparison/"
        f"weighting_sensitivity_gaia_error_ratio_comparison.fig",

    params:
        config_name="weighting_sensitivity_gaia/fig_error_ratio_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/error_ratio_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_gaia_error_ratio_comparison.pdf",
        archives=",".join(
            f"{_gaia_scheme_folder(scheme)}/propagated_formal_errors.npz"
            for scheme in SCHEMES
        ),
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/plot_error_ratio_comparison.log",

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


rule plot_weighting_sensitivity_gaia_weights_comparison:
    """The 1σ each scheme assigned, one series per scheme, with its distribution.

    The comparison figures above compare the schemes' *fits*; this one shows the
    quantity the fits inherit.  The left column is the scheme's resolution -
    ``per_set`` assigns one sigma for the whole Gaia set, so its points form a
    single horizontal band, while ``reported`` varies from observation to
    observation and ``fixed_alac_components`` assigns one sigma per transit - and
    the right column is how the sigma distributions differ.  The weights are read
    from each scheme's filtered collection, so they are the ones the fit used
    rather than a recomputation.
    """

    input:
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/weighting_sensitivity_gaia/fig_weights_comparison.yaml"
        ),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_gaia_weights_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_gaia_weights_comparison.fig",

    params:
        config_name="weighting_sensitivity_gaia/fig_weights_comparison",
        folder=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/weights_comparison",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="weighting_sensitivity_gaia_weights_comparison.pdf",
        # One ``label=path`` override per scheme, in the order the figure draws
        # them.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        collections=[
            f"+collections.{scheme}={_gaia_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],
        labels=",".join(f'"{label}"' for label in SCHEMES.values()),

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/plot_weights_comparison.log",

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


rule write_weighting_sensitivity_gaia:
    """Residual RMS, reduced chi-squared, mean residual and Ljung-Box per scheme.

    The table scores only the Gaia observations: the ground-based and Voyager 2
    sets keep the weighting the final ephemeris uses, so they are identical across
    the six fits and would only dilute the comparison.

    The Ljung-Box statistic is computed on the whitened residuals, so it is valid
    for ``fixed_alac_components``, whose weight matrix correlates every pair of
    observations within a transit.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/weighting_sensitivity_gaia/table_weighting_sensitivity_gaia.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_gaia/write_weighting_sensitivity_gaia.yaml"),
        observations=f"{COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        # The script always writes the CSV and the Markdown, plus one LaTeX file
        # per style the table config names (booktabs and aa).  An undeclared
        # output is invisible to Snakemake and can go stale.
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia/"
        f"weighting_sensitivity_gaia.csv",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia/"
        f"weighting_sensitivity_gaia.md",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia/"
        f"weighting_sensitivity_gaia_booktabs.tex",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia/"
        f"weighting_sensitivity_gaia_aa.tex",

    params:
        config_name="weighting_sensitivity_gaia/write_weighting_sensitivity_gaia",
        folder=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia",
        table_config="conf/weighting_sensitivity_gaia/table_weighting_sensitivity_gaia.yaml",
        output_name="weighting_sensitivity_gaia",
        # One ``label=path`` override per scheme, in the row order the table
        # shows.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_gaia_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_gaia_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia/"
        f"weighting_sensitivity_gaia.log",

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


rule write_weighting_sensitivity_gaia_calibration:
    """Chi-squared calibration of each scheme: RMS(z), both tail probabilities.

    The companion to ``write_weighting_sensitivity_gaia``.  That table
    reports how well each scheme fitted; this one reports whether the sigmas each
    scheme assigned are honest, which is a different question.  The two tail
    probabilities are the lower and upper tails of the chi-squared distribution
    with ``2N - p`` degrees of freedom evaluated at the observed statistic, so a
    small lower tail is evidence that the assigned sigmas are too large.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/weighting_sensitivity_gaia/table_weighting_sensitivity_gaia_calibration.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_gaia/write_weighting_sensitivity_gaia_calibration.yaml"),
        observations=f"{COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_calibration/"
        f"weighting_sensitivity_gaia_calibration.csv",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_calibration/"
        f"weighting_sensitivity_gaia_calibration.md",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_calibration/"
        f"weighting_sensitivity_gaia_calibration_booktabs.tex",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_calibration/"
        f"weighting_sensitivity_gaia_calibration_aa.tex",

    params:
        config_name="weighting_sensitivity_gaia/write_weighting_sensitivity_gaia_calibration",
        folder=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_calibration",
        table_config="conf/weighting_sensitivity_gaia/table_weighting_sensitivity_gaia_calibration.yaml",
        output_name="weighting_sensitivity_gaia_calibration",
        # One ``label=path`` override per scheme, in the row order the table
        # shows.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_gaia_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_gaia_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_calibration/"
        f"weighting_sensitivity_gaia_calibration.log",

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


rule write_weighting_sensitivity_gaia_weights_overview:
    """The sigmas each Gaia weighting scheme assigned, one row per scheme.

    The reduction of the per-scheme weight figures: the same statistics pooled
    over the Gaia observations, so the six schemes can be read against each other
    in one place.  This is the table that answers the chapter's question directly
    - how much the choice of scheme moves the weights - before any fit is
    compared.  ``chi2/nu`` and ``Q_20`` are the scores that say whether the sigmas
    were honest, which is the other half of the question.
    """

    input:
        "conf/weighting_sensitivity_gaia/table_weighting_sensitivity_gaia_weights_overview.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/weighting_sensitivity_gaia/write_weighting_sensitivity_gaia_weights_overview.yaml"),
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        estimation_outputs=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation_output.tudat",
            scheme=list(SCHEMES),
        ),
        collections=expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/filtered_observations.tudat",
            scheme=list(SCHEMES),
        ),

    output:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_weights_overview/"
        f"weighting_sensitivity_gaia_weights_overview.csv",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_weights_overview/"
        f"weighting_sensitivity_gaia_weights_overview.md",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_weights_overview/"
        f"weighting_sensitivity_gaia_weights_overview_booktabs.tex",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_weights_overview/"
        f"weighting_sensitivity_gaia_weights_overview_aa.tex",

    params:
        config_name="weighting_sensitivity_gaia/write_weighting_sensitivity_gaia_weights_overview",
        folder=f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_weights_overview",
        table_config="conf/weighting_sensitivity_gaia/table_weighting_sensitivity_gaia_weights_overview.yaml",
        output_name="weighting_sensitivity_gaia_weights_overview",
        # One ``label=path`` override per scheme, in the row order the table
        # shows.  Hydra's override grammar cannot carry a nested mapping on the
        # command line, so the mapping is built from these.
        outputs=[
            f"+estimation_outputs.{scheme}={_gaia_scheme_folder(scheme)}/estimation_output.tudat"
            for scheme in SCHEMES
        ],
        collections=[
            f"+collections.{scheme}={_gaia_scheme_folder(scheme)}/filtered_observations.tudat"
            for scheme in SCHEMES
        ],

    log:
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_weights_overview/"
        f"weighting_sensitivity_gaia_weights_overview.log",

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


rule all_weighting_sensitivity_gaia:
    input:
        expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/estimation_log.log",
            scheme=list(SCHEMES),
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/figures/{{figure}}/"
            f"weighting_sensitivity_gaia_{{figure}}_{{scheme}}.pdf",
            scheme=list(SCHEMES),
            figure=SCHEME_FIGURES,
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/{{scheme}}/figures/{{figure}}/"
            f"weighting_sensitivity_gaia_{{figure}}_{{scheme}}.fig",
            scheme=list(SCHEMES),
            figure=SCHEME_FIGURES,
        ),
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_gaia_mahalanobis_residuals_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/mahalanobis_residuals_comparison/"
        f"weighting_sensitivity_gaia_mahalanobis_residuals_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/rsw_difference_comparison/"
        f"weighting_sensitivity_gaia_rsw_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/rsw_difference_comparison/"
        f"weighting_sensitivity_gaia_rsw_difference_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/equinoctial_difference_comparison/"
        f"weighting_sensitivity_gaia_equinoctial_difference_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/equinoctial_difference_comparison/"
        f"weighting_sensitivity_gaia_equinoctial_difference_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/formal_errors_rsw_comparison/"
        f"weighting_sensitivity_gaia_formal_errors_rsw_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/formal_errors_rsw_comparison/"
        f"weighting_sensitivity_gaia_formal_errors_rsw_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/error_ratio_comparison/"
        f"weighting_sensitivity_gaia_error_ratio_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/error_ratio_comparison/"
        f"weighting_sensitivity_gaia_error_ratio_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_gaia_whitened_residual_scatter_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/whitened_residual_scatter_comparison/"
        f"weighting_sensitivity_gaia_whitened_residual_scatter_comparison.fig",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_gaia_weights_comparison.pdf",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/figures/weights_comparison/"
        f"weighting_sensitivity_gaia_weights_comparison.fig",
        expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia/"
            f"weighting_sensitivity_gaia_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_calibration/"
            f"weighting_sensitivity_gaia_calibration_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        expand(
            f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_weights_overview/"
            f"weighting_sensitivity_gaia_weights_overview_{{style}}.tex",
            style=TABLE_STYLES,
        ),
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_weights_overview/"
        f"weighting_sensitivity_gaia_weights_overview.csv",
        f"{WEIGHTING_SENSITIVITY_GAIA_FOLDER}/tables/weighting_sensitivity_gaia_weights_overview/"
        f"weighting_sensitivity_gaia_weights_overview.md",
