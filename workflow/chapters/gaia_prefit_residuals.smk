""" Gaia pre-fit residuals workflow

Quantify the pre-fit residuals of the Gaia astrometry of the three Neptune
satellites Gaia resolves, and ask whether the systematic part of those residuals
carries a signal.

The chapter is the Gaia half of the pre-fit residual study.  The ground-based and
Voyager 2 astrometry stays in ``prefit_residuals.smk``; everything that reads a
Gaia collection lives here, because the three bodies need three collections, three
reference ephemerides and three sets of diagnostics, and keeping them together is
what makes the comparison between them readable.

It produces, per body:

Residuals
    ``radec_<source>``, ``scan_<source>``
        The pre-fit residuals in the layout that suits a Gaia collection: RA
        against Dec with the epoch as colour, and the along-scan / across-scan
        decomposition.  The scan frame is what makes the systematics diagnostics
        below well defined, so the two belong together.
Systematics
    ``transit_mean_autocorrelation_<source>``
        The discrete autocorrelation of the per-transit mean residuals.  A white
        series has no memory; a correlated one does, and the lag at which the
        correlation dies says how fast the error decorrelates.
    ``transit_mean_semivariogram_<source>``
        How the scatter between transits grows with their separation.  Unlike the
        autocorrelation this does not assume a stationary mean, so a drift shows
        up as a rising semivariance rather than being subtracted away.
    ``transit_mean_sine_scan_<source>``
        The fitted amplitude at each physically motivated period - the body's own
        rotation, Gaia's spin and precession, the synodic month, the year.  The
        targeted counterpart of the periodogram: it asks how much of *this* period
        is present, not whether some period is.
    ``transit_mean_periodogram_<source>``
        The untargeted Lomb-Scargle search, with the highest peak's false-alarm
        probability.
    ``transit_mean_magnitude_correlation_<source>``
        The correlation between the transit-mean residual and the observed G
        magnitude.  A correlation would point at the photocenter - albedo markings
        or an extended body - rather than at the ephemeris.
Table
    ``gaia_prefit_systematics_<body>``
        One row per diagnostic and scan-frame component: the statistic, its
        significance and the sample it rests on.

To produce those it implements rules to

1. draw the two residual figures of each body
2. draw the five systematics figures of each body
3. write the per-body systematics table

The collections and the residuals themselves are built by the generic
``generate_observations`` and ``calc_prefit_residuals`` rules in
``prefit_residuals.smk``, which cover every source.  Those two rules are
source-agnostic - the source name selects the config and nothing else - so
duplicating them here would give two implementations of one job.  This chapter
reads their artifacts and writes nothing back.

Why three bodies
----------------
Triton is the body the thesis fits, so its pre-fit residuals are the baseline.
Nereid and Proteus are the comparison: they are the same kind of measurement -
Gaia's astrometric centroid of a Neptune satellite - taken against two different
kernel ephemerides, with angular radii spanning 62 mas down to 7.8 mas.  Running
the same five diagnostics on all three is what separates a property of the Gaia
instrument from a property of one body.

These three are the only Neptune satellites Gaia resolves.  Galatea and Larissa
are absent because Gaia has no astrometry of them: the DR4 entries carrying those
names are the main-belt asteroids 74 Galatea and 1162 Larissa, which sit 3.2 and
3.8 AU from the Sun and up to 170 degrees from Neptune.  The moons themselves
never clear Neptune's glare - Galatea orbits at 2.84" and Larissa at 3.37"
against a 2.27" planetary disk, so both are lost in it - and the SSO pipeline,
which centroids isolated point sources, cannot detect them.

Why one table per body
----------------------
The three bodies have different rotation periods, different transit counts and
different angular radii, so a combined table would mix three different samples in
one file and invite reading a row across bodies as if it were comparable.  One
table per body keeps each sample's statistics next to the sample they describe.

The transit counts are not close: Triton and Nereid have 52 transits each, Proteus
has 2.  Every diagnostic that needs a series of transits is therefore undefined
for Proteus, and the table reports it as undefined rather than dropping the rows -
a missing diagnostic is a property of the sample, and hiding it would make the
table look like a complete result.

Why the reference ephemeris differs per body
--------------------------------------------
The residuals are taken against the kernel that carries the body, and no single
kernel carries all three:

===========  ======================
Triton       ``nep097.bsp``
Nereid       ``nep105.bsp``
Proteus      ``nep098_part-3.bsp``
===========  ======================

The Triton figures therefore say "with respect to NEP097" and the other two say
"with respect to NEP098" or "NEP105".  They are not interchangeable, and the
figure titles name the reference so a reader cannot mistake one for another.

Why the transit mean
--------------------
Within a transit the observing geometry is essentially fixed, so the samples
share one systematic offset and are not independent draws.  Treating every
observation as an independent sample would overstate every significance by the
within-transit sample count.  The transit mean is the independent unit, and it is
also the quantity the systematic error is the spread of.

The transit decomposition and the four reductions are pure functions in
``orbitdet.analysis.systematics``, so the figures and the tables cannot disagree.
The named periods the sine scan tests are resolved per body from
``orbitdet.analysis.periods``, so the same config asks a physically meaningful
question of Triton (5.877 d) and of Nereid (0.483 d).
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

#: The pre-fit residual stage.  The residual figures keep the paths they were
#: published under before this chapter existed, so a thesis reference to
#: ``figures/radec_gaia/radec_gaia.pdf`` still resolves.
PREFIT_RESIDUALS_FOLDER = f"{RESULTS_ROOT}/prefit_residuals"

#: This chapter's own artifacts.  The systematics figures and the tables are new,
#: so they get a folder of their own rather than being mixed into the pre-fit
#: stage's, which is what lets the chapter be deleted and regenerated in
#: isolation.
GAIA_PREFIT_RESIDUALS_FOLDER = f"{RESULTS_ROOT}/gaia_prefit_residuals"

#: The three bodies, keyed by the source name their artifacts live under.
#:
#: ``gaia`` is Triton's collection and keeps that name because it predates the
#: other three; renaming it would move every artifact path the chapter's earlier
#: figures were published under.  The value is the body name, which is what the
#: new artifacts are named after.
GAIA_SOURCES = {
    "gaia": "triton",
    "gaia_nereid": "nereid",
    "gaia_proteus": "proteus",
}

#: The same mapping the other way round, so a rule keyed on the body can find the
#: collection it reads.  The new artifacts are named after the body rather than
#: the source: ``transit_mean_autocorrelation_triton`` reads better than
#: ``transit_mean_autocorrelation_gaia``, and the source name is an artifact of
#: Triton's collection predating the other three.
GAIA_BODIES = {body: source for source, body in GAIA_SOURCES.items()}

#: The two per-body residual figures.  Each name is both the
#: ``figures/<name>_<source>/`` folder and the figure part of the output stem,
#: so the rule, the folder and the file name stay in step.  The rule prefixes
#: the stem with the stage, because the figures are uploaded as one flat folder.
RESIDUAL_FIGURES = ["radec", "scan"]

#: The five transit-mean diagnostics, drawn once per body.
#:
#: Each name is both the ``figures/<name>_<body>/`` folder and the figure part
#: of the output stem.  The figure configs are shared across the three bodies -
#: the plotter resolves the target name and the rotation period from the
#: collection - so only the output path carries the body.
SYSTEMATICS_FIGURES = [
    "transit_mean_autocorrelation",
    "transit_mean_semivariogram",
    "transit_mean_sine_scan",
    "transit_mean_periodogram",
    "transit_mean_magnitude_correlation",
]

#: Wildcard constraint for the source wildcard.  The longer names come first so
#: the alternation cannot match ``gaia`` as a prefix of ``gaia_nereid``.
SOURCE_CONSTRAINT = "|".join(sorted(GAIA_SOURCES, key=len, reverse=True))

#: Wildcard constraint for the body wildcard.
BODY_CONSTRAINT = "|".join(GAIA_BODIES)


rule plot_gaia_prefit_residuals:
    """Draw one residual figure of one body.

    ``radec`` is a scatter in RA/Dec with the epoch as colour, which is what makes
    a Gaia figure readable: the transits are dense in time and sparse in sky, so a
    residual-versus-epoch panel would be a solid band.  ``scan`` is the
    along-scan / across-scan decomposition, which is the frame the systematics
    diagnostics are defined in.
    """

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/prefit/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=lambda wildcards: hydra_dependencies(
            f"conf/prefit_residuals/fig_{wildcards.figure}_{wildcards.source}.yaml"
        ),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}_{{source}}/"
        f"gaia_prefit_residuals_{{figure}}_{{source}}.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}_{{source}}/"
        f"gaia_prefit_residuals_{{figure}}_{{source}}.fig",

    wildcard_constraints:
        figure="|".join(RESIDUAL_FIGURES),
        source=SOURCE_CONSTRAINT,

    params:
        config_name=lambda wildcards: (
            f"prefit_residuals/fig_{wildcards.figure}_{wildcards.source}"
        ),
        folder=lambda wildcards: (
            f"{PREFIT_RESIDUALS_FOLDER}/figures/{wildcards.figure}_{wildcards.source}"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"gaia_prefit_residuals_{wildcards.figure}_{wildcards.source}.pdf"
        ),

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_{{figure}}_{{source}}.log",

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


rule plot_gaia_prefit_systematics:
    """Draw one transit-mean diagnostic of one body.

    The five diagnostics share one config each across the three bodies: the
    plotter resolves the target name from the collection's ``observed_object`` and
    the rotation period from ``orbitdet.analysis.periods``, so the same file asks
    a physically meaningful question of every body.  Only the output path carries
    the body.

    The rule is keyed on the body rather than the source, because these artifacts
    are new and can be named after the body they describe.  The source name is an
    artifact of Triton's collection predating the other three, and
    ``transit_mean_autocorrelation_triton`` reads better than
    ``transit_mean_autocorrelation_gaia``.
    """

    input:
        observations=lambda wildcards: (
            f"{PREFIT_RESIDUALS_FOLDER}/{GAIA_BODIES[wildcards.body]}/prefit/"
            f"observations.tudat"
        ),
        standard_frame=lambda wildcards: (
            f"{PREFIT_RESIDUALS_FOLDER}/{GAIA_BODIES[wildcards.body]}/prefit/"
            f"standard_frame.parquet"
        ),
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=lambda wildcards: hydra_dependencies(
            f"conf/gaia_prefit_residuals/fig_{wildcards.figure}.yaml"
        ),

    output:
        # The five configs are shared across the three bodies, so the rule names
        # the file after both the figure and the body.
        f"{GAIA_PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}_{{body}}/"
        f"gaia_prefit_residuals_{{figure}}_{{body}}.pdf",
        f"{GAIA_PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}_{{body}}/"
        f"gaia_prefit_residuals_{{figure}}_{{body}}.fig",

    wildcard_constraints:
        figure="|".join(SYSTEMATICS_FIGURES),
        body=BODY_CONSTRAINT,

    params:
        config_name=lambda wildcards: f"gaia_prefit_residuals/fig_{wildcards.figure}",
        folder=lambda wildcards: (
            f"{GAIA_PREFIT_RESIDUALS_FOLDER}/figures/"
            f"{wildcards.figure}_{wildcards.body}"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"gaia_prefit_residuals_{wildcards.figure}_{wildcards.body}.pdf"
        ),

    log:
        f"{GAIA_PREFIT_RESIDUALS_FOLDER}/plot_{{figure}}_{{body}}.log",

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


rule write_gaia_prefit_systematics:
    """Write the systematics table of one body.

    The tabular counterpart of the five figures: the statistic that decides
    whether the residual series carries structure, its significance, and the
    sample it rests on.  Both read the same pure functions, so they cannot
    disagree.

    A diagnostic that cannot be computed on the collection is reported with NaN
    statistics rather than dropped, so a missing diagnostic is visible rather than
    absent.
    """

    input:
        # The shared fragment the table config's ``defaults`` list pulls in is
        # declared separately, because the loader that resolves that list is not
        # the Hydra composer, so hydra_dependencies() below does not see it.
        "conf/gaia_prefit_residuals/_gaia_prefit_systematics.yaml",
        # The table config itself is named by a plain key for the same reason.
        table_config=lambda wildcards: (
            f"conf/gaia_prefit_residuals/table_gaia_prefit_systematics_{wildcards.body}.yaml"
        ),
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/gaia_prefit_residuals/write_gaia_prefit_systematics.yaml"),
        observations=lambda wildcards: (
            f"{PREFIT_RESIDUALS_FOLDER}/{GAIA_BODIES[wildcards.body]}/prefit/"
            f"observations.tudat"
        ),
        standard_frame=lambda wildcards: (
            f"{PREFIT_RESIDUALS_FOLDER}/{GAIA_BODIES[wildcards.body]}/prefit/"
            f"standard_frame.parquet"
        ),

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{GAIA_PREFIT_RESIDUALS_FOLDER}/tables/gaia_prefit_systematics_{{body}}/"
        f"gaia_prefit_systematics_{{body}}.csv",
        f"{GAIA_PREFIT_RESIDUALS_FOLDER}/tables/gaia_prefit_systematics_{{body}}/"
        f"gaia_prefit_systematics_{{body}}.md",
        f"{GAIA_PREFIT_RESIDUALS_FOLDER}/tables/gaia_prefit_systematics_{{body}}/"
        f"gaia_prefit_systematics_{{body}}.tex",

    wildcard_constraints:
        body=BODY_CONSTRAINT,

    params:
        config_name="gaia_prefit_residuals/write_gaia_prefit_systematics",
        folder=lambda wildcards: (
            f"{GAIA_PREFIT_RESIDUALS_FOLDER}/tables/gaia_prefit_systematics_{wildcards.body}"
        ),
        table_config=lambda wildcards: (
            f"conf/gaia_prefit_residuals/table_gaia_prefit_systematics_{wildcards.body}.yaml"
        ),
        output_name=lambda wildcards: f"gaia_prefit_systematics_{wildcards.body}",

    log:
        f"{GAIA_PREFIT_RESIDUALS_FOLDER}/tables/gaia_prefit_systematics_{{body}}/"
        f"gaia_prefit_systematics_{{body}}.log",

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


rule all_gaia_prefit_residuals:
    input:
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}_{{source}}/"
            f"gaia_prefit_residuals_{{figure}}_{{source}}.pdf",
            figure=RESIDUAL_FIGURES,
            source=list(GAIA_SOURCES),
        ),
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}_{{source}}/"
            f"gaia_prefit_residuals_{{figure}}_{{source}}.fig",
            figure=RESIDUAL_FIGURES,
            source=list(GAIA_SOURCES),
        ),
        expand(
            f"{GAIA_PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}_{{body}}/"
            f"gaia_prefit_residuals_{{figure}}_{{body}}.pdf",
            figure=SYSTEMATICS_FIGURES,
            body=list(GAIA_BODIES),
        ),
        expand(
            f"{GAIA_PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}_{{body}}/"
            f"gaia_prefit_residuals_{{figure}}_{{body}}.fig",
            figure=SYSTEMATICS_FIGURES,
            body=list(GAIA_BODIES),
        ),
        expand(
            f"{GAIA_PREFIT_RESIDUALS_FOLDER}/tables/gaia_prefit_systematics_{{body}}/"
            f"gaia_prefit_systematics_{{body}}.tex",
            body=list(GAIA_BODIES),
        ),
