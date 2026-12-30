""" Gaia post-fit residual systematics workflow

Determine whether the systematic part of the Gaia post-fit residuals carries a
signal that explains why it is so much larger than the archive's formal errors
predict.

The final-ephemeris chapter reduces the Gaia observations against the fitted
trajectory and reports the residual scatter split into a within-transit (random)
and a between-transit (systematic) part.  The systematic part is the larger of
the two by more than an order of magnitude, and the question this chapter asks is
whether that excess is *structure* - a signal with a shape - or an understated
error budget.

It produces:

Autocorrelation
    ``transit_mean_autocorrelation``
        The discrete autocorrelation of the per-transit mean residuals.  A white
        series has no memory; a correlated one does, and the lag at which the
        correlation dies says how fast the error decorrelates.
Semivariogram
    ``transit_mean_semivariogram``
        How the scatter between transits grows with their separation.  Unlike the
        autocorrelation this does not assume a stationary mean, so a drift shows
        up as a rising semivariance rather than being subtracted away.
Sine scan
    ``transit_mean_sine_scan``
        The fitted amplitude at each physically motivated period - Triton's
        rotation, Gaia's spin and precession, the synodic month, the year.  The
        targeted counterpart of the periodogram: it asks how much of *this* period
        is present, not whether some period is.
Periodogram
    ``transit_mean_periodogram``
        The untargeted Lomb-Scargle search, with the highest peak's false-alarm
        probability.
Magnitude correlation
    ``transit_mean_magnitude_correlation``
        The correlation between the transit-mean residual and the observed G
        magnitude.  A correlation would point at the photocenter - albedo markings
        or an extended body - rather than at the ephemeris.
Table
    ``gaia_residual_systematics``
        One row per diagnostic and scan-frame component: the statistic, its
        significance and the sample it rests on.

To produce those it implements rules to

1. draw the five diagnostics from the post-fit Gaia collection
2. write the summary table

Every rule reads the same artifacts the final-ephemeris chapter wrote - the
post-fit collection carrying the residuals and the standard frame carrying the
provenance columns - so this chapter re-runs nothing upstream.  The transit
decomposition and the four reductions are pure functions in
``orbitdet.analysis.systematics``, so the figures and the table cannot disagree.

Why the transit mean
--------------------
Within a transit the observing geometry is essentially fixed, so the samples
share one systematic offset and are not independent draws.  Treating 420
observations as 420 independent samples would overstate every significance by the
within-transit sample count.  The transit mean is the independent unit, and it is
also the quantity the systematic error is the spread of.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

GAIA_RESIDUAL_SYSTEMATICS_FOLDER = f"{RESULTS_ROOT}/gaia_residual_systematics"

#: The post-fit residual stage of the final-ephemeris chapter.  This chapter
#: reads it and writes nothing back, so the two stages cannot collide.
POSTFIT_FOLDER = f"{RESULTS_ROOT}/final_ephemeris/postfit"

#: The Gaia post-fit collection and its standard frame.  The collection carries
#: the residuals; the frame carries the provenance columns and the photometry the
#: magnitude diagnostic correlates against.
POSTFIT_OBSERVATIONS = f"{POSTFIT_FOLDER}/gaia/residuals/observations.tudat"
POSTFIT_STANDARD_FRAME = f"{POSTFIT_FOLDER}/gaia/residuals/standard_frame.parquet"

#: Every figure the chapter draws.
#:
#: Each name is both the ``figures/<name>/`` folder and the figure part of the
#: output stem, so the rule, the folder and the file name stay in step.  The
#: rule prefixes the stem with the stage, because the figures are uploaded as
#: one flat folder.
FIGURES = [
    "transit_mean_autocorrelation",
    "transit_mean_semivariogram",
    "transit_mean_sine_scan",
    "transit_mean_periodogram",
    "transit_mean_magnitude_correlation",
]


rule plot_transit_mean_autocorrelation:
    """Discrete autocorrelation of the per-transit mean residuals.

    One panel per scan-frame component, with the white-noise band and the
    Ljung-Box statistic.  A point outside the band is a lag at which the series
    remembers itself, which is what makes the formal errors - computed as if the
    transits were independent - too small.
    """

    input:
        observations=POSTFIT_OBSERVATIONS,
        standard_frame=POSTFIT_STANDARD_FRAME,
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/gaia_residual_systematics/fig_transit_mean_autocorrelation.yaml"
        ),

    output:
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_autocorrelation/"
        f"gaia_residual_systematics_transit_mean_autocorrelation.pdf",
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_autocorrelation/"
        f"gaia_residual_systematics_transit_mean_autocorrelation.fig",

    params:
        config_name="gaia_residual_systematics/fig_transit_mean_autocorrelation",
        folder=f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_autocorrelation",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="gaia_residual_systematics_transit_mean_autocorrelation.pdf",

    log:
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/plot_transit_mean_autocorrelation.log",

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


rule plot_transit_mean_semivariogram:
    """Semivariogram of the per-transit mean residuals.

    One panel per scan-frame component, with the nugget, the sill and the range
    annotated.  The semivariogram is the companion to the autocorrelation because
    it does not assume a stationary mean: a slow drift raises the semivariance at
    long lags instead of being subtracted away.
    """

    input:
        observations=POSTFIT_OBSERVATIONS,
        standard_frame=POSTFIT_STANDARD_FRAME,
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/gaia_residual_systematics/fig_transit_mean_semivariogram.yaml"
        ),

    output:
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_semivariogram/"
        f"gaia_residual_systematics_transit_mean_semivariogram.pdf",
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_semivariogram/"
        f"gaia_residual_systematics_transit_mean_semivariogram.fig",

    params:
        config_name="gaia_residual_systematics/fig_transit_mean_semivariogram",
        folder=f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_semivariogram",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="gaia_residual_systematics_transit_mean_semivariogram.pdf",

    log:
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/plot_transit_mean_semivariogram.log",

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


rule plot_transit_mean_sine_scan:
    """Fitted sinusoid amplitude at each physically motivated period.

    One panel per scan-frame component.  The named periods are the ones a physical
    effect would sit at: Triton's rotation (an albedo marking), Gaia's spin and
    precession (an attitude artefact), the synodic month and the year.  A bar is
    drawn in red when the fit reaches the configured significance level.
    """

    input:
        observations=POSTFIT_OBSERVATIONS,
        standard_frame=POSTFIT_STANDARD_FRAME,
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/gaia_residual_systematics/fig_transit_mean_sine_scan.yaml"
        ),

    output:
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_sine_scan/"
        f"gaia_residual_systematics_transit_mean_sine_scan.pdf",
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_sine_scan/"
        f"gaia_residual_systematics_transit_mean_sine_scan.fig",

    params:
        config_name="gaia_residual_systematics/fig_transit_mean_sine_scan",
        folder=f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_sine_scan",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="gaia_residual_systematics_transit_mean_sine_scan.pdf",

    log:
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/plot_transit_mean_sine_scan.log",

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


rule plot_transit_mean_periodogram:
    """Lomb-Scargle periodogram of the per-transit mean residuals.

    One panel per scan-frame component, with the highest peak's period and
    false-alarm probability annotated.  The transit means are irregularly
    sampled, so the Lomb-Scargle estimator is the right one; a Welch PSD would
    need the series resampled onto a uniform grid, which would invent samples
    where there are none.
    """

    input:
        observations=POSTFIT_OBSERVATIONS,
        standard_frame=POSTFIT_STANDARD_FRAME,
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/gaia_residual_systematics/fig_transit_mean_periodogram.yaml"
        ),

    output:
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_periodogram/"
        f"gaia_residual_systematics_transit_mean_periodogram.pdf",
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_periodogram/"
        f"gaia_residual_systematics_transit_mean_periodogram.fig",

    params:
        config_name="gaia_residual_systematics/fig_transit_mean_periodogram",
        folder=f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_periodogram",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="gaia_residual_systematics_transit_mean_periodogram.pdf",

    log:
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/plot_transit_mean_periodogram.log",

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


rule plot_transit_mean_magnitude_correlation:
    """Correlation between the per-transit mean residual and the observed magnitude.

    One panel per scan-frame component.  A correlation here would point at the
    photocenter rather than at the ephemeris: Gaia's astrometric position is the
    brightness-weighted centroid, so a change in the brightness distribution moves
    the measured position without moving the body.
    """

    input:
        observations=POSTFIT_OBSERVATIONS,
        standard_frame=POSTFIT_STANDARD_FRAME,
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/gaia_residual_systematics/fig_transit_mean_magnitude_correlation.yaml"
        ),

    output:
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_magnitude_correlation/"
        f"gaia_residual_systematics_transit_mean_magnitude_correlation.pdf",
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_magnitude_correlation/"
        f"gaia_residual_systematics_transit_mean_magnitude_correlation.fig",

    params:
        config_name="gaia_residual_systematics/fig_transit_mean_magnitude_correlation",
        folder=f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/transit_mean_magnitude_correlation",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="gaia_residual_systematics_transit_mean_magnitude_correlation.pdf",

    log:
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/plot_transit_mean_magnitude_correlation.log",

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


rule write_gaia_residual_systematics:
    """Every systematics diagnostic as one table, one row per component.

    The tabular counterpart of the five figures: the statistic that decides
    whether the residual series carries structure, its significance, and the
    sample it rests on.  Both read the same pure functions, so they cannot
    disagree.

    A diagnostic that cannot be computed on the collection is reported with NaN
    statistics rather than dropped, so a missing diagnostic is visible rather
    than absent.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/gaia_residual_systematics/table_gaia_residual_systematics.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/gaia_residual_systematics/write_gaia_residual_systematics.yaml"),
        observations=POSTFIT_OBSERVATIONS,
        standard_frame=POSTFIT_STANDARD_FRAME,

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/tables/gaia_residual_systematics/"
        f"gaia_residual_systematics.csv",
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/tables/gaia_residual_systematics/"
        f"gaia_residual_systematics.md",
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/tables/gaia_residual_systematics/"
        f"gaia_residual_systematics.tex",

    params:
        config_name="gaia_residual_systematics/write_gaia_residual_systematics",
        folder=f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/tables/gaia_residual_systematics",
        table_config="conf/gaia_residual_systematics/table_gaia_residual_systematics.yaml",
        output_name="gaia_residual_systematics",

    log:
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/tables/gaia_residual_systematics/"
        f"gaia_residual_systematics.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            output_name={params.output_name} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule all_gaia_residual_systematics:
    input:
        expand(
            f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/{{figure}}/"
            f"gaia_residual_systematics_{{figure}}.pdf",
            figure=FIGURES,
        ),
        expand(
            f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/figures/{{figure}}/"
            f"gaia_residual_systematics_{{figure}}.fig",
            figure=FIGURES,
        ),
        f"{GAIA_RESIDUAL_SYSTEMATICS_FOLDER}/tables/gaia_residual_systematics/"
        f"gaia_residual_systematics.tex",
