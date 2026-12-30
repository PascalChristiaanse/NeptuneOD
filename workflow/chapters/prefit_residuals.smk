""" Pre-fit residuals workflow

Quantify the pre-fit residuals of the Triton astrometry with respect to NEP097.

It produces:

Residuals
    ``radec_ground_based``, ``scatter_ground_based``, ``density_ground_based``,
    ``radec_voyager``
        The pre-fit residuals of the non-Gaia sources against NEP097, in the
        layout that suits each: RA/Dec against epoch, a scatter and a density
        contour of the ground-based cloud.
    ``radec_ground_based_by_observatory``
        The ground-based RA/Dec figure sliced to one observing station per
        figure, grouped by academic source, so the datasets measured on the same
        instrument can be compared against each other.
    ``scatter_ground_based_by_observatory``
        The same slice of the RA-vs-Dec scatter.  The RA/Dec figure shows a
        dataset offset in one coordinate as a band, the scatter shows an offset
        in a direction as a displaced cloud.
    ``density_ground_based_by_observatory``
        The same slice of the RA-vs-Dec density contours.  A station's datasets
        overlap heavily in the residual plane, so a scatter hides which cloud
        belongs to which dataset; a contour set per dataset shows each one's
        shape and centre.
    ``outlier_rejection``
        Which pre-fit residuals the fit discarded, with the thresholds it
        applied.  This describes the fit's *input* set rather than the fitted
        trajectory, which is why it belongs to this chapter.
    ``outlier_rejection_voyager``
        The same rejection restricted to Voyager 2, whose 5" band is wide enough
        that the discarded points need their own figure to be readable.
Tables
    ``prefit_residual_summary``
        Observation count, mean residual and residual RMS per source, in the
        layout the Triton astrometry literature uses.
    ``gaia_transit_error_components``
        Gaia's random (within-transit) and systematic (between-transit) error
        components in the scan frame.
    ``correction_impact``
        The statistical effect of each preprocessing correction, separately: how
        much it shifts the measurement and how much it changes the residual RMS
        and the residual component correlation.
    ``observation_nights``
        Observation count and observation-night count per dataset, with the
        nights per observation beside them.  A night is a run of observations
        separated by less than the weighting config's gap, so the count is the
        number of independent timeframes the dataset's observations rest on.
    ``observation_nights_by_observatory``
        The same counts per observing station, pooling the several datasets one
        station published into one row.

The tables read the combined collection, which holds Triton only, so Nereid
contributes no row to any of them.  Adding it there is a change to the collection
stage rather than to this chapter.

Outlier rejection without the estimation
----------------------------------------
The rejection used to be a side effect of the estimation stage: it computed the
pre-fit residuals, applied the configured strategies and saved the filtered
collection and the report.  Nothing in the rejection needs the estimator - the
current strategies threshold the stored residuals and the standard-frame columns
- so ``apply_outlier_rejection`` applies it directly to a collection that already
carries its residuals.  That is what lets the outlier figures and the pre-fit
tables be built without a fit.

The combined collection is reduced to pre-fit residuals by
``calc_combined_prefit_residuals``, which uses the estimation stage's dynamics
and kernels so the residuals are bit-identical to the ones the fit sees.  The
rejection then runs on that collection, and the figures and tables read the
result.  The estimation stage still applies the same rejection to the same
residuals; the two agree by construction, and the component is the one that
records it for the pre-fit chapter.

The Gaia figures live in ``gaia_prefit_residuals.smk``.  There are three Gaia
collections - Triton, Nereid and Proteus - each against a different reference
ephemeris, and each carrying five systematics diagnostics; keeping them in one
chapter is what makes the comparison between the three bodies readable.  The two
rules below still build every collection and every residual, Gaia included,
because they are source-agnostic: the source name selects the config and nothing
else.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

PREFIT_RESIDUALS_FOLDER = f"{RESULTS_ROOT}/prefit_residuals"

#: The observing stations the ground-based astrometry comes from, as MPC codes.
#:
#: The per-station residual figures are drawn one per entry, so this list is what
#: decides how many of them exist.  It is the set the ground-based collection
#: actually carries, not every code the MPC catalogue knows: a code with no
#: observations would produce an empty figure.  ``083`` is included here and not
#: in the final-ephemeris chapter's list because the pre-fit stage draws the
#: collection before any rejection, so its single Kyiv observation is still
#: present.
GROUND_BASED_OBSERVATORIES = [
    "083",
    "119",
    "188",
    "286",
    "327",
    "337",
    "673",
    "689",
    "874",
]

#: The stations a *density* figure can be drawn for.
#:
#: A kernel density estimate needs at least two points per cluster, and Kyiv's
#: single observation has no shape to contour.  The plotter drops such a cluster
#: and raises when every cluster is that small, so the station is left out of the
#: density figures rather than producing a job that always fails.  The other
#: plotters draw a lone point happily, so they keep the full list.
DENSITY_OBSERVATORIES = [code for code in GROUND_BASED_OBSERVATORIES if code != "083"]

#: The final-ephemeris collection: every Triton observation the fit consumes.
#:
#: The combined pre-fit residual stage reduces it, and the outlier-rejection
#: component then applies the configured rejection to that reduction.  The
#: chapter reads the collection rather than the estimation stage's artifacts, so
#: the outlier figures and the pre-fit tables no longer need a fit to exist.
FINAL_EPHEMERIS_FOLDER = f"{RESULTS_ROOT}/final_ephemeris"
COLLECTION_FOLDER = f"{FINAL_EPHEMERIS_FOLDER}/observation_collection"

#: The combined source: the one collection holding every Triton observation.
#:
#: It is not in ``SOURCES`` because it is not collected here - the final-ephemeris
#: chapter owns the collection - and because its residual stage needs the
#: estimation stage's dynamics rather than the per-source models.
COMBINED_SOURCE = "combined"

#: The observation sources, each collected and reduced on its own.
#:
#: The residual plotters draw every row of the collection they are given, so a
#: figure that must show one source only needs a collection holding that source
#: only.  That is why the chapter builds one collection per source rather than
#: one for all of them.
#:
#: The three Gaia sources are listed here because the collection and residual
#: stages are source-agnostic and there is no reason to write them twice.  Their
#: figures are drawn in ``gaia_prefit_residuals.smk``, which is where the three
#: bodies are compared.  Each Gaia source has its own reference ephemeris -
#: NEP097 for Triton, NEP105 for Nereid, NEP098 for Proteus - so no two of them
#: can share a residual stage.  The longer names come first so the alternation
#: prefers them; the ``/`` that follows the wildcard in every path already
#: disambiguates, so the order is a convention rather than a requirement.
SOURCES = [
    "ground_based",
    "voyager",
    "gaia_nereid",
    "gaia_proteus",
    "gaia",
]

#: Every figure this chapter draws.
#:
#: Each name is both the ``figures/<name>/`` folder and the figure part of the
#: output stem, so the rule, the folder and the file name stay in step.  The
#: rule prefixes the stem with the stage, because the figures are uploaded as
#: one flat folder.
#: The Gaia figures are not listed: they are drawn in
#: ``gaia_prefit_residuals.smk``, which owns the four-body comparison.
FIGURES = [
    "radec_ground_based",
    "radec_ground_based_annual_phase",
    "scatter_ground_based",
    "density_ground_based",
    "radec_voyager",
    "outlier_rejection",
    "outlier_rejection_voyager",
]

#: The per-station pre-fit residual figures, one per entry of
#: :data:`GROUND_BASED_OBSERVATORIES`.
#:
#: Kept out of :data:`FIGURES` because that list is expanded into one path per
#: name, and these names carry a wildcard: the station is part of the file name,
#: so the paths have to be expanded over the station list as well.
OBSERVATORY_FIGURES = [
    "radec_ground_based_by_observatory",
    "scatter_ground_based_by_observatory",
]

#: The per-station figures that need more than one observation per cluster, and so
#: are expanded over :data:`DENSITY_OBSERVATORIES` instead.
DENSITY_FIGURES = ["density_ground_based_by_observatory"]


rule generate_observations:
    """Build the observation collection of one source."""

    input:
        script=python_dependencies("scripts/generate_observation_collection.py"),
        config=lambda wildcards: hydra_dependencies(
            f"conf/prefit_residuals/coll_{wildcards.source}.yaml"
        ),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/observations.tudat",
        f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/standard_frame.parquet",

    wildcard_constraints:
        source="|".join(SOURCES),

    params:
        config_name=lambda wildcards: f"prefit_residuals/coll_{wildcards.source}",
        folder=lambda wildcards: f"{PREFIT_RESIDUALS_FOLDER}/{wildcards.source}",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/observation_collection.log",

    shell:
        """
        {PYTHON} scripts/generate_observation_collection.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            > {log} 2>&1
        """


rule calc_prefit_residuals:
    """Compute the residuals of one source with respect to NEP097."""

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/standard_frame.parquet",
        script=python_dependencies("scripts/prefit_residuals.py"),
        config=lambda wildcards: hydra_dependencies(
            f"conf/prefit_residuals/calc_{wildcards.source}.yaml"
        ),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/prefit/observations.tudat",
        f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/prefit/standard_frame.parquet",
        f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/prefit/observation_source.json",

    wildcard_constraints:
        source="|".join(SOURCES),

    params:
        config_name=lambda wildcards: f"prefit_residuals/calc_{wildcards.source}",
        folder=lambda wildcards: f"{PREFIT_RESIDUALS_FOLDER}/{wildcards.source}/prefit",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/calc_prefit_residuals.log",

    shell:
        """
        {PYTHON} scripts/prefit_residuals.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule calc_combined_prefit_residuals:
    """Reduce the combined final-ephemeris collection to pre-fit residuals.

    The collection is the one the fit consumes: every Triton observation from the
    ground-based, Voyager 2 and Gaia sources.  The dynamics and kernel set are the
    estimation stage's, so the residuals are bit-identical to the ones the fit
    sees - which is what lets the outlier-rejection figures and the pre-fit
    tables read this stage instead of the estimation artifacts.

    The collection itself is built by the final-ephemeris chapter, which owns it;
    this rule only reduces it.
    """

    input:
        observations=f"{COLLECTION_FOLDER}/observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        script=python_dependencies("scripts/prefit_residuals.py"),
        config=hydra_dependencies("conf/prefit_residuals/calc_combined.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/observations.tudat",
        f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/standard_frame.parquet",
        f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/observation_source.json",

    params:
        config_name="prefit_residuals/calc_combined",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/calc_combined_prefit_residuals.log",

    shell:
        """
        {PYTHON} scripts/prefit_residuals.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule apply_outlier_rejection:
    """Apply the configured outlier rejection to one pre-fit residual collection.

    The rejection used to be a side effect of the estimation stage, which made
    every consumer of the rejection report depend on a full fit.  Nothing in the
    rejection needs the estimator: the configured strategies threshold the stored
    residuals and the standard-frame columns, so this rule applies them directly
    and writes the two artifacts the figures and tables read.

    ``filtered_observations.tudat``
        The post-rejection collection.  Diffing it against the input marks the
        rejected rows, which is how the figures and tables identify them.
    ``outlier_rejection_metadata.json``
        The per-set report: how many observations each set held, how many
        survived, and the per-strategy breakdown.
    """

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/prefit/standard_frame.parquet",
        script=python_dependencies("scripts/apply_outlier_rejection.py"),
        config=hydra_dependencies("conf/apply_outlier_rejection.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/outlier_rejection/filtered_observations.tudat",
        f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/outlier_rejection/outlier_rejection_metadata.json",

    wildcard_constraints:
        source="|".join([*SOURCES, COMBINED_SOURCE]),

    params:
        folder=lambda wildcards: f"{PREFIT_RESIDUALS_FOLDER}/{wildcards.source}/outlier_rejection",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/apply_outlier_rejection.log",

    shell:
        """
        {PYTHON} scripts/apply_outlier_rejection.py \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_radec_prefit_residuals_ground_based:
    """RA/Dec pre-fit residuals of the ground-based astrometry, per observatory.

    The residuals are the per-source ones, reduced against NEP097 with the
    chapter-5 dynamics: that is what a pre-fit residual means in this chapter,
    and the figure must not silently switch to another model.

    It also reads the post-rejection collection, so the access layer can mark
    the rows the fit discarded.  Without it every row is accepted and
    ``plot_outliers: false`` filters nothing, which is how the discarded
    observations used to reach the axes.  The rejection runs on the combined
    collection, so the rows it marks are the rows the *fit* discarded - the set
    this figure is meant to hide.
    """

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/standard_frame.parquet",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_radec_ground_based.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based/prefit_residuals_radec_ground_based.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based/prefit_residuals_radec_ground_based.fig",

    params:
        config_name="prefit_residuals/fig_radec_ground_based",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="prefit_residuals_radec_ground_based.pdf",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_radec_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            filtered_observations={input.filtered_observations} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_radec_prefit_residuals_ground_based_annual_phase:
    """RA/Dec pre-fit residuals of the ground-based astrometry, folded by year.

    ``plot_radec_prefit_residuals_ground_based`` with the epoch replaced by the
    day of the year: every observation is placed at its position within the
    calendar year, so the years overlay and an annually repeating systematic
    lines up in one column instead of being spread across a century of epochs.

    It reads the same artifacts as the epoch figure, so the two cannot disagree
    about which residuals they draw.  The opposition markers are dropped in the
    figure config: they mark a point in the year, and the fold already puts every
    year on one axis.
    """

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/standard_frame.parquet",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies(
            "conf/prefit_residuals/fig_radec_ground_based_annual_phase.yaml"
        ),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based_annual_phase/prefit_residuals_radec_ground_based_annual_phase.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based_annual_phase/prefit_residuals_radec_ground_based_annual_phase.fig",

    params:
        config_name="prefit_residuals/fig_radec_ground_based_annual_phase",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based_annual_phase",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="prefit_residuals_radec_ground_based_annual_phase.pdf",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_radec_ground_based_annual_phase.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            filtered_observations={input.filtered_observations} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_radec_prefit_residuals_ground_based_by_observatory:
    """RA/Dec pre-fit residuals of one station, grouped by academic source.

    ``plot_radec_prefit_residuals_ground_based`` with a ``select`` added: the same
    residuals, sliced to one observing station and grouped by published dataset
    instead of by station.  Grouping by the station would draw a single series
    once the slice is applied, so the series have to be the datasets for the
    figure to say anything.

    The station is a wildcard rather than nine rules, because the figures differ
    only in the value the config interpolates.  ``select`` in the figure config is
    written against that value, so the rule overrides one key and the config does
    the slicing.

    The override is quoted (``observatory='689'``) because the code is a string
    key into ``observatory_labels``: an unquoted ``689`` is an integer, and Hydra
    cannot interpolate an integer as a config key.
    """

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/standard_frame.parquet",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=lambda wildcards: hydra_dependencies(
            "conf/prefit_residuals/fig_radec_ground_based_by_observatory.yaml",
            overrides=[f"observatory='{wildcards.observatory}'"],
        ),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based_by_observatory/prefit_residuals_radec_ground_based_by_observatory_{{observatory}}.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based_by_observatory/prefit_residuals_radec_ground_based_by_observatory_{{observatory}}.fig",

    wildcard_constraints:
        observatory="|".join(GROUND_BASED_OBSERVATORIES),

    params:
        config_name="prefit_residuals/fig_radec_ground_based_by_observatory",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based_by_observatory",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"prefit_residuals_radec_ground_based_by_observatory_{wildcards.observatory}.pdf"
        ),

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_radec_ground_based_by_observatory_{{observatory}}.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            filtered_observations={input.filtered_observations} \
            observatory='{wildcards.observatory}' \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_scatter_prefit_residuals_ground_based:
    """RA/Dec pre-fit residual scatter of the ground-based astrometry, per observatory."""

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/standard_frame.parquet",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_scatter_ground_based.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/scatter_ground_based/prefit_residuals_scatter_ground_based.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/scatter_ground_based/prefit_residuals_scatter_ground_based.fig",

    params:
        config_name="prefit_residuals/fig_scatter_ground_based",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/scatter_ground_based",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="prefit_residuals_scatter_ground_based.pdf",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_scatter_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            filtered_observations={input.filtered_observations} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_scatter_prefit_residuals_ground_based_by_observatory:
    """RA/Dec pre-fit residual scatter of one station, per academic source.

    ``plot_scatter_prefit_residuals_ground_based`` with a ``select`` added: the
    same RA-vs-Dec cloud, sliced to one observing station and grouped by published
    dataset instead of by station.  Grouping by the station would draw a single
    marker shape once the slice is applied, so the shapes have to be the datasets
    for the figure to say anything.

    The RA/Dec figure shows the residuals against time, which is where a dataset
    offset in one coordinate shows up as a band; this one shows RA against Dec,
    which is where a dataset offset in a *direction* shows up as a displaced
    cloud.  Both are drawn per station so the datasets of one instrument can be
    compared.

    The station is a wildcard rather than nine rules, because the figures differ
    only in the value the config interpolates.  ``select`` in the figure config is
    written against that value, so the rule overrides one key and the config does
    the slicing.

    The override is quoted (``observatory='689'``) because the code is a string
    key into ``observatory_labels``: an unquoted ``689`` is an integer, and Hydra
    cannot interpolate an integer as a config key.
    """

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/standard_frame.parquet",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=lambda wildcards: hydra_dependencies(
            "conf/prefit_residuals/fig_scatter_ground_based_by_observatory.yaml",
            overrides=[f"observatory='{wildcards.observatory}'"],
        ),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/scatter_ground_based_by_observatory/prefit_residuals_scatter_ground_based_by_observatory_{{observatory}}.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/scatter_ground_based_by_observatory/prefit_residuals_scatter_ground_based_by_observatory_{{observatory}}.fig",

    wildcard_constraints:
        observatory="|".join(GROUND_BASED_OBSERVATORIES),

    params:
        config_name="prefit_residuals/fig_scatter_ground_based_by_observatory",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/scatter_ground_based_by_observatory",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"prefit_residuals_scatter_ground_based_by_observatory_{wildcards.observatory}.pdf"
        ),

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_scatter_ground_based_by_observatory_{{observatory}}.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            filtered_observations={input.filtered_observations} \
            observatory='{wildcards.observatory}' \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_density_prefit_residuals_ground_based:
    """RA/Dec pre-fit residual density of the ground-based astrometry, per observatory."""

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/standard_frame.parquet",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_density_ground_based.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/density_ground_based/prefit_residuals_density_ground_based.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/density_ground_based/prefit_residuals_density_ground_based.fig",

    params:
        config_name="prefit_residuals/fig_density_ground_based",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/density_ground_based",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="prefit_residuals_density_ground_based.pdf",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_density_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            filtered_observations={input.filtered_observations} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_density_prefit_residuals_ground_based_by_observatory:
    """RA/Dec pre-fit residual density of one station, per academic source.

    ``plot_density_prefit_residuals_ground_based`` with a ``select`` added: the
    same contour sets, sliced to one observing station and grouped by published
    dataset instead of by station.  Grouping by the station would draw a single
    contour set once the slice is applied, so the sets have to be the datasets for
    the figure to say anything.

    A station's datasets overlap heavily in the residual plane, so a scatter of
    them hides which cloud belongs to which dataset.  A contour set per dataset
    shows each one's shape and centre, which is what makes a systematic in one
    reduction visible.

    The station is a wildcard rather than nine rules, because the figures differ
    only in the value the config interpolates.  ``select`` in the figure config is
    written against that value, so the rule overrides one key and the config does
    the slicing.

    The override is quoted (``observatory='689'``) because the code is a string
    key into ``observatory_labels``: an unquoted ``689`` is an integer, and Hydra
    cannot interpolate an integer as a config key.
    """

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/standard_frame.parquet",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=lambda wildcards: hydra_dependencies(
            "conf/prefit_residuals/fig_density_ground_based_by_observatory.yaml",
            overrides=[f"observatory='{wildcards.observatory}'"],
        ),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/density_ground_based_by_observatory/prefit_residuals_density_ground_based_by_observatory_{{observatory}}.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/density_ground_based_by_observatory/prefit_residuals_density_ground_based_by_observatory_{{observatory}}.fig",

    wildcard_constraints:
        observatory="|".join(DENSITY_OBSERVATORIES),

    params:
        config_name="prefit_residuals/fig_density_ground_based_by_observatory",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/density_ground_based_by_observatory",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"prefit_residuals_density_ground_based_by_observatory_{wildcards.observatory}.pdf"
        ),

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_density_ground_based_by_observatory_{{observatory}}.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            filtered_observations={input.filtered_observations} \
            observatory='{wildcards.observatory}' \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_radec_prefit_residuals_voyager:
    """RA/Dec pre-fit residuals of the Voyager 2 astrometry."""

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/voyager/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/voyager/prefit/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_radec_voyager.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_voyager/prefit_residuals_radec_voyager.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_voyager/prefit_residuals_radec_voyager.fig",

    params:
        config_name="prefit_residuals/fig_radec_voyager",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_voyager",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="prefit_residuals_radec_voyager.pdf",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_radec_voyager.log",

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


rule plot_outlier_rejection:
    """Accepted vs rejected pre-fit residuals, with the applied thresholds.

    The rejected rows are only recoverable from a pair: the collection saved
    *with* its pre-fit residuals (every row present, so the rejected ones still
    carry a residual) and the post-rejection collection (diffing the two marks
    the removed rows).  Both are this chapter's own artifacts - the combined
    pre-fit residual stage and the outlier-rejection component - so the figure no
    longer needs the estimation stage to have run.

    The figure lives in this chapter because it describes the fit's *input* set -
    which pre-fit residuals were discarded - rather than the fitted trajectory.
    """

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/observations.tudat",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_outlier_rejection.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/outlier_rejection/prefit_residuals_outlier_rejection.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/outlier_rejection/prefit_residuals_outlier_rejection.fig",

    params:
        config_name="prefit_residuals/fig_outlier_rejection",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/outlier_rejection",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="prefit_residuals_outlier_rejection.pdf",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_outlier_rejection.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            filtered_observations={input.filtered_observations} \
            standard_frame={input.standard_frame} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule plot_outlier_rejection_voyager:
    """Accepted vs rejected Voyager 2 pre-fit residuals, with the thresholds.

    The combined figure draws every source on one pair of axes, which is what
    makes the rejection comparable across sources but leaves the Voyager 2 points
    crowded into a few months of a 64-year span.  This figure gives them their own
    axes, so the 5" band the spacecraft's astrometry is held to - and the nine
    points it discards - can be read against the Triton encounter.
    """

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/voyager/prefit/observations.tudat",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/voyager/outlier_rejection/filtered_observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/voyager/prefit/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_outlier_rejection_voyager.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/outlier_rejection_voyager/prefit_residuals_outlier_rejection_voyager.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/outlier_rejection_voyager/prefit_residuals_outlier_rejection_voyager.fig",

    params:
        config_name="prefit_residuals/fig_outlier_rejection_voyager",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/outlier_rejection_voyager",
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="prefit_residuals_outlier_rejection_voyager.pdf",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_outlier_rejection_voyager.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            filtered_observations={input.filtered_observations} \
            standard_frame={input.standard_frame} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule write_prefit_residual_summary:
    """Pre-fit residual statistics per source, as an A&A table.

    One row per dataset, with the observation count, the mean residual and the
    RMS of each coordinate component side by side - the layout the Triton
    astrometry literature uses.

    The table reads the combined collection pair, not the per-source pre-fit
    collections.  Those never had outlier rejection applied, so they carry no
    ``rejected`` flag and ``accepted()`` would return every row - including the
    outliers the fit discarded.  That is a large error on a source with a few bad
    points (nm0003: 0.494" instead of 0.108"), so the table reads the pair that
    records the rejection.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.  The shared fragment its
        # ``defaults`` list pulls in is declared separately for the same reason.
        "conf/tables/_source_labels.yaml",
        "conf/prefit_residuals/table_prefit_residual_summary.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/prefit_residuals/write_prefit_residual_summary.yaml"),
        observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/observations.tudat",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/standard_frame.parquet",

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{PREFIT_RESIDUALS_FOLDER}/tables/prefit_residual_summary/prefit_residual_summary.csv",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/prefit_residual_summary/prefit_residual_summary.md",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/prefit_residual_summary/prefit_residual_summary.tex",

    params:
        config_name="prefit_residuals/write_prefit_residual_summary",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/tables/prefit_residual_summary",
        table_config="conf/prefit_residuals/table_prefit_residual_summary.yaml",
        output_name="prefit_residual_summary",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/tables/prefit_residual_summary/prefit_residual_summary.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            output_name={params.output_name} \
            observations={input.observations} \
            filtered_observations={input.filtered_observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule write_gaia_transit_error_components:
    """Gaia random and systematic error components, as an A&A table.

    One row per scan-frame axis, with the pooled within-transit scatter (random)
    and the spread of the transit means (systematic).  This is the tabular
    counterpart of the ``gaia_transit_error_components`` figure; both read the
    same computation, so they cannot disagree.

    The table reads the combined collection pair rather than the chapter's own
    Gaia collection, so ``include_rejected: false`` can drop the rows the fit
    discarded.  The chapter's collection never had rejection applied and carries
    no ``rejected`` flag, so every row would contribute.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/prefit_residuals/table_gaia_transit_error_components.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/prefit_residuals/write_gaia_transit_error_components.yaml"),
        observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/observations.tudat",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/standard_frame.parquet",

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{PREFIT_RESIDUALS_FOLDER}/tables/gaia_transit_error_components/"
        f"gaia_transit_error_components.csv",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/gaia_transit_error_components/"
        f"gaia_transit_error_components.md",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/gaia_transit_error_components/"
        f"gaia_transit_error_components.tex",

    params:
        config_name="prefit_residuals/write_gaia_transit_error_components",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/tables/gaia_transit_error_components",
        table_config="conf/prefit_residuals/table_gaia_transit_error_components.yaml",
        output_name="gaia_transit_error_components",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/tables/gaia_transit_error_components/"
        f"gaia_transit_error_components.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            output_name={params.output_name} \
            observations={input.observations} \
            filtered_observations={input.filtered_observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule write_transit_error_components_ground_based:
    """Random and systematic error components of the ground-based residuals.

    One row per canonical ``(alpha, delta)`` axis, with the pooled within-cluster
    scatter (random) and the spread of the cluster means (systematic).  The
    clusters are the 8 h timeframes the weighting partitions on, so a cluster is
    the same unit the fit uses.

    The table reads the source's own pre-fit collection rather than the combined
    pair: the ground-based sets are the source, so there is nothing to scope out,
    and the per-source collection is what the chapter already builds.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.  Its ``defaults`` list is
        # resolved by the table loader, so the base and the label fragment are
        # declared as bare paths.
        "conf/prefit_residuals/table_transit_error_components_ground_based.yaml",
        "conf/prefit_residuals/_transit_error_components.yaml",
        "conf/tables/_source_labels.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/prefit_residuals/write_transit_error_components_ground_based.yaml"),
        observations=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/standard_frame.parquet",

    output:
        # The table's own run directory, so ``initialize()`` cannot overwrite
        # another table's provenance.  A single writer style writes ``<name>.tex``
        # with no style suffix.
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_ground_based/transit_error_components_ground_based.csv",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_ground_based/transit_error_components_ground_based.md",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_ground_based/transit_error_components_ground_based.tex",

    params:
        config_name="prefit_residuals/write_transit_error_components_ground_based",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_ground_based",
        table_config="conf/prefit_residuals/table_transit_error_components_ground_based.yaml",
        output_name="transit_error_components_ground_based",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_ground_based/"
        f"transit_error_components_ground_based.log",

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


rule write_transit_error_components_voyager:
    """Random and systematic error components of the Voyager 2 residuals.

    One row per canonical ``(alpha, delta)`` axis, with the pooled within-cluster
    scatter (random) and the spread of the cluster means (systematic).  The
    clusters are the 8 h timeframes the weighting partitions on, so a cluster is
    one tracking pass.

    The table reads the source's own pre-fit collection rather than the combined
    pair: the Voyager 2 set is the source, so there is nothing to scope out.
    """

    input:
        "conf/prefit_residuals/table_transit_error_components_voyager.yaml",
        "conf/prefit_residuals/_transit_error_components.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/prefit_residuals/write_transit_error_components_voyager.yaml"),
        observations=f"{PREFIT_RESIDUALS_FOLDER}/voyager/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/voyager/prefit/standard_frame.parquet",

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_voyager/transit_error_components_voyager.csv",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_voyager/transit_error_components_voyager.md",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_voyager/transit_error_components_voyager.tex",

    params:
        config_name="prefit_residuals/write_transit_error_components_voyager",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_voyager",
        table_config="conf/prefit_residuals/table_transit_error_components_voyager.yaml",
        output_name="transit_error_components_voyager",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_voyager/"
        f"transit_error_components_voyager.log",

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


rule write_transit_error_components_gaia:
    """Random and systematic error components of the Gaia residuals.

    One row per scan-frame axis (along-scan, across-scan), with the pooled
    within-transit scatter (random) and the spread of the transit means
    (systematic).  The 30 min gap makes a cluster one transit.

    This is the same computation as ``write_gaia_transit_error_components`` but
    reported in arcseconds rather than mas, so the three per-source tables share
    a unit.  It reads the source's own pre-fit collection, which is the Gaia-only
    collection the chapter builds.
    """

    input:
        "conf/prefit_residuals/table_transit_error_components_gaia.yaml",
        "conf/prefit_residuals/_transit_error_components.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/prefit_residuals/write_transit_error_components_gaia.yaml"),
        observations=f"{PREFIT_RESIDUALS_FOLDER}/gaia/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/gaia/prefit/standard_frame.parquet",

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_gaia/transit_error_components_gaia.csv",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_gaia/transit_error_components_gaia.md",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_gaia/transit_error_components_gaia.tex",

    params:
        config_name="prefit_residuals/write_transit_error_components_gaia",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_gaia",
        table_config="conf/prefit_residuals/table_transit_error_components_gaia.yaml",
        output_name="transit_error_components_gaia",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_gaia/"
        f"transit_error_components_gaia.log",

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


rule write_correction_ledger:
    """Record the correction vector each in-place preprocessing step applied.

    The standard frame keeps both sides of the reorientation correction, so that
    one is measurable from the frame.  The gnomonic inverse and Gaia's photocenter
    and light-deflection shifts are applied *in place* - the frame is built from
    the already-corrected values - so nothing downstream can tell what they were.
    This rule recomputes them from the same ephemerides the ingestion used and
    writes one row per observation and correction.

    The dynamics and kernel set are the collection stage's, so the recomputed
    vectors are the ones the ingestion actually applied.  A different ephemeris
    would give a different ledger.
    """

    input:
        script=python_dependencies("scripts/write_correction_ledger.py"),
        config=hydra_dependencies("conf/write_correction_ledger.yaml"),
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/standard_frame.parquet",

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/correction_ledger.parquet",

    params:
        folder=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/write_correction_ledger.log",

    shell:
        """
        {PYTHON} scripts/write_correction_ledger.py \
            hydra.run.dir={params.folder} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule write_correction_impact:
    """Statistical effect of each preprocessing correction, as an A&A table.

    One row per correction, with the size of the shift it applies and the change
    it makes to the residual statistics.  The corrections are reported
    separately, so one that matters cannot hide behind one that does not.

    The table reads the combined collection pair, so ``delta_rms`` and
    ``delta_rho`` describe the fit's actual input set rather than the
    pre-rejection one.  A correction that is not applied - because it is not
    wired into the pipeline, or because the ledger was not built - renders as a
    dash rather than as a zero.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/prefit_residuals/table_correction_impact.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/prefit_residuals/write_correction_impact.yaml"),
        observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/standard_frame.parquet",
        correction_ledger=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/correction_ledger.parquet",

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{PREFIT_RESIDUALS_FOLDER}/tables/correction_impact/correction_impact.csv",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/correction_impact/correction_impact.md",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/correction_impact/correction_impact.tex",

    params:
        config_name="prefit_residuals/write_correction_impact",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/tables/correction_impact",
        table_config="conf/prefit_residuals/table_correction_impact.yaml",
        output_name="correction_impact",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/tables/correction_impact/correction_impact.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            output_name={params.output_name} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            correction_ledger={input.correction_ledger} \
            > {log} 2>&1
        """


rule write_observation_nights:
    """Observation-night counts per dataset, as an A&A table.

    One row per dataset, with the observation count, the number of nights those
    observations span and the ratio between them.  The observation count alone
    does not say how much independent information a dataset carries: 874
    observations spread over 872 nights and 874 spread over 15 nights are very
    different datasets, and only the night count tells them apart.

    A night is a run of observations separated by less than the configured gap,
    which is the same clustering the weighting subsystem partitions on and the
    post-fit table counts its independent measurements with.  The count is taken
    per observation set, so two datasets are never merged into one night series.

    The table reads the combined collection pair, so ``include_rejected: false``
    drops the rows the fit discarded and the counts describe the fit's input set.
    The chapter's own per-source collections never had rejection applied and
    carry no ``rejected`` flag, so every row would contribute.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.  The shared fragments its
        # ``defaults`` list pulls in are declared separately for the same reason.
        "conf/prefit_residuals/_observation_nights.yaml",
        "conf/tables/_source_labels.yaml",
        "conf/prefit_residuals/table_observation_nights.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/prefit_residuals/write_observation_nights.yaml"),
        observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/observations.tudat",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/standard_frame.parquet",

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights/observation_nights.csv",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights/observation_nights.md",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights/observation_nights.tex",

    params:
        config_name="prefit_residuals/write_observation_nights",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights",
        table_config="conf/prefit_residuals/table_observation_nights.yaml",
        output_name="observation_nights",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights/observation_nights.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            output_name={params.output_name} \
            observations={input.observations} \
            filtered_observations={input.filtered_observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule write_observation_nights_by_observatory:
    """Observation-night counts per observing station, as an A&A table.

    The same counts as ``write_observation_nights``, grouped by
    ``observatory_code`` instead of by ``source_set_id``.  The two answer
    different questions about one collection: the per-dataset table says how many
    nights each published dataset rests on, this one says how many nights each
    station observed, pooling the several datasets a station published into one
    row.  A station that published twice - Flagstaff, Pico dos Dias, Sheshan -
    therefore contributes one row here and two or more there.

    The count is still taken per set, so a station group that spans several
    sources keeps each set's own series: the count is the sum of the per-set
    counts rather than a re-clustering of the pooled epochs.

    The rows are named from ``conf/tables/_observatory_labels.yaml`` rather than
    by the raw MPC code, and the spacecraft identifiers (``Gaia``, ``Voyager 2``)
    fall back to themselves because they are not ground stations.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.  The shared fragments its
        # ``defaults`` list pulls in are declared separately for the same reason.
        "conf/prefit_residuals/_observation_nights.yaml",
        "conf/tables/_observatory_labels.yaml",
        "conf/prefit_residuals/table_observation_nights_by_observatory.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/prefit_residuals/write_observation_nights_by_observatory.yaml"),
        observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/observations.tudat",
        filtered_observations=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/outlier_rejection/filtered_observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/standard_frame.parquet",

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights_by_observatory/"
        f"observation_nights_by_observatory.csv",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights_by_observatory/"
        f"observation_nights_by_observatory.md",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights_by_observatory/"
        f"observation_nights_by_observatory.tex",

    params:
        config_name="prefit_residuals/write_observation_nights_by_observatory",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights_by_observatory",
        table_config="conf/prefit_residuals/table_observation_nights_by_observatory.yaml",
        output_name="observation_nights_by_observatory",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights_by_observatory/"
        f"observation_nights_by_observatory.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            output_name={params.output_name} \
            observations={input.observations} \
            filtered_observations={input.filtered_observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule write_bibliography:
    """The bibliography of the observation collection, as an A&A table.

    One row per cited paper, de-duplicated across the datasets that cite it, so
    the chapter can cite exactly the papers its figures rest on rather than the
    whole NSDB catalogue.  The ``datasets`` column names every dataset in the
    collection that cites the paper, which is what makes the table a statement
    about this collection rather than a reading list.

    The table reads the collection config rather than an artifact: the papers are
    a property of the datasets the collection is built from, not of the fit.  The
    script composes the config, so the nested collection fragments resolve
    exactly as they do when the collection is generated.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/prefit_residuals/table_bibliography.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/prefit_residuals/write_bibliography.yaml"),
        # The collection config and every dataset config it composes.  The script
        # reads them, so editing a dataset's bibliography must re-run the table.
        collection=hydra_dependencies(
            "conf/collection/classical_plus_voyager_plus_gaia.yaml"
        ),

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{PREFIT_RESIDUALS_FOLDER}/tables/bibliography/bibliography.csv",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/bibliography/bibliography.md",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/bibliography/bibliography.tex",

    params:
        config_name="prefit_residuals/write_bibliography",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/tables/bibliography",
        table_config="conf/prefit_residuals/table_bibliography.yaml",
        output_name="bibliography",
        collection_config="conf/collection/classical_plus_voyager_plus_gaia.yaml",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/tables/bibliography/bibliography.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            output_name={params.output_name} \
            collection_config={params.collection_config} \
            > {log} 2>&1
        """


rule all_prefit_residuals:
    input:
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/prefit/observation_source.json",
            source=SOURCES,
        ),
        f"{PREFIT_RESIDUALS_FOLDER}/{COMBINED_SOURCE}/prefit/observation_source.json",
        # Only the two sources a figure or table consumes are rejected here.  The
        # rule is generic, so any other source can be requested by name, but
        # building a report nothing reads would be work for its own sake.
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/outlier_rejection/outlier_rejection_metadata.json",
            source=[COMBINED_SOURCE, "voyager"],
        ),
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}/prefit_residuals_{{figure}}.pdf",
            figure=FIGURES,
        ),
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}/prefit_residuals_{{figure}}.fig",
            figure=FIGURES,
        ),
        # The per-station figures carry the station in the file name, so they are
        # expanded over the station list as well as the figure list.  The density
        # figures are expanded over their own list, which drops the stations too
        # small to estimate a density for.
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}/prefit_residuals_{{figure}}_{{observatory}}.pdf",
            figure=OBSERVATORY_FIGURES,
            observatory=GROUND_BASED_OBSERVATORIES,
        ),
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}/prefit_residuals_{{figure}}_{{observatory}}.fig",
            figure=OBSERVATORY_FIGURES,
            observatory=GROUND_BASED_OBSERVATORIES,
        ),
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}/prefit_residuals_{{figure}}_{{observatory}}.pdf",
            figure=DENSITY_FIGURES,
            observatory=DENSITY_OBSERVATORIES,
        ),
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}/prefit_residuals_{{figure}}_{{observatory}}.fig",
            figure=DENSITY_FIGURES,
            observatory=DENSITY_OBSERVATORIES,
        ),
        f"{PREFIT_RESIDUALS_FOLDER}/tables/prefit_residual_summary/prefit_residual_summary.tex",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/gaia_transit_error_components/"
        f"gaia_transit_error_components.tex",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_ground_based/transit_error_components_ground_based.tex",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_voyager/transit_error_components_voyager.tex",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/transit_error_components_gaia/transit_error_components_gaia.tex",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/correction_impact/correction_impact.tex",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights/observation_nights.tex",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/observation_nights_by_observatory/"
        f"observation_nights_by_observatory.tex",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/bibliography/bibliography.csv",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/bibliography/bibliography.md",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/bibliography/bibliography.tex",
