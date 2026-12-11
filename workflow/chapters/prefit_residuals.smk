""" Pre-fit residuals workflow

Quantify the pre-fit residuals of the Triton astrometry with respect to NEP097.

It produces:

Residuals
    ``radec_ground_based``, ``scatter_ground_based``,
    ``density_ground_based``, ``radec_voyager``, ``radec_gaia``, ``scan_gaia``
        The pre-fit residuals of each source against NEP097, in the layout that
        suits it: RA/Dec against epoch, a scatter and a density contour of the
        ground-based cloud, and the Gaia scan frame.
    ``outlier_rejection``
        Which pre-fit residuals the fit discarded, with the thresholds it
        applied.  This describes the fit's *input* set rather than the fitted
        trajectory, which is why it belongs to this chapter even though it reads
        the estimation stage's artifacts.
Tables
    ``prefit_residual_summary``
        Observation count and residual RMS per source, in the layout the Triton
        astrometry literature uses.
    ``gaia_transit_error_components``
        Gaia's random (within-transit) and systematic (between-transit) error
        components in the scan frame.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

PREFIT_RESIDUALS_FOLDER = f"{RESULTS_ROOT}/prefit_residuals"

#: The final-ephemeris estimation stage's artifacts.  The outlier-rejection
#: figure and the two tables read the collection pair that records the rejection,
#: which only that stage writes: the pre-fit chapter's own collections never had
#: rejection applied, so they cannot say which observations the fit discarded.
FINAL_EPHEMERIS_FOLDER = f"{RESULTS_ROOT}/final_ephemeris"
ESTIMATION_FOLDER = f"{FINAL_EPHEMERIS_FOLDER}/estimation"
COLLECTION_FOLDER = f"{FINAL_EPHEMERIS_FOLDER}/observation_collection"

#: The observation sources, each collected and reduced on its own.
#:
#: The residual plotters draw every row of the collection they are given, so a
#: figure that must show one source only needs a collection holding that source
#: only.  That is why the chapter builds three collections rather than one.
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
    "radec_ground_based",
    "scatter_ground_based",
    "density_ground_based",
    "radec_voyager",
    "radec_gaia",
    "scan_gaia",
    "outlier_rejection",
]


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


rule plot_radec_prefit_residuals_ground_based:
    """RA/Dec pre-fit residuals of the ground-based astrometry, per observatory."""

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_radec_ground_based.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based/radec_ground_based.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based/radec_ground_based.fig",

    params:
        config_name="prefit_residuals/fig_radec_ground_based",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_ground_based",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_radec_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_scatter_prefit_residuals_ground_based:
    """RA/Dec pre-fit residual scatter of the ground-based astrometry, per observatory."""

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_scatter_ground_based.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/scatter_ground_based/scatter_ground_based.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/scatter_ground_based/scatter_ground_based.fig",

    params:
        config_name="prefit_residuals/fig_scatter_ground_based",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/scatter_ground_based",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_scatter_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_density_prefit_residuals_ground_based:
    """RA/Dec pre-fit residual density of the ground-based astrometry, per observatory."""

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/ground_based/prefit/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_density_ground_based.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/density_ground_based/density_ground_based.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/density_ground_based/density_ground_based.fig",

    params:
        config_name="prefit_residuals/fig_density_ground_based",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/density_ground_based",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_density_ground_based.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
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
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_voyager/radec_voyager.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_voyager/radec_voyager.fig",

    params:
        config_name="prefit_residuals/fig_radec_voyager",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_voyager",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_radec_voyager.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_radec_prefit_residuals_gaia:
    """RA/Dec pre-fit residuals of the Gaia astrometry, as a scatter in epoch."""

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/gaia/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/gaia/prefit/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_radec_gaia.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_gaia/radec_gaia.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_gaia/radec_gaia.fig",

    params:
        config_name="prefit_residuals/fig_radec_gaia",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/radec_gaia",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_radec_gaia.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_scan_prefit_residuals_gaia:
    """Along- and across-scan pre-fit residuals of the Gaia astrometry."""

    input:
        observations=f"{PREFIT_RESIDUALS_FOLDER}/gaia/prefit/observations.tudat",
        standard_frame=f"{PREFIT_RESIDUALS_FOLDER}/gaia/prefit/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_scan_gaia.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/scan_gaia/scan_gaia.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/scan_gaia/scan_gaia.fig",

    params:
        config_name="prefit_residuals/fig_scan_gaia",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/scan_gaia",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/plot_scan_gaia.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule plot_outlier_rejection:
    """Accepted vs rejected pre-fit residuals, with the applied thresholds.

    The rejected rows are only recoverable from the pair the estimation stage
    writes: the collection saved *with* its pre-fit residuals (every row present,
    so the rejected ones still carry a residual) and the post-rejection
    collection (diffing the two marks the removed rows).

    The figure lives in this chapter because it describes the fit's *input* set -
    which pre-fit residuals were discarded - rather than the fitted trajectory.
    It reads the estimation stage's artifacts because that is the only place the
    rejection is recorded.
    """

    input:
        observations=f"{ESTIMATION_FOLDER}/prefit_residuals_observations.tudat",
        filtered_observations=f"{ESTIMATION_FOLDER}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",
        script=python_dependencies("scripts/plot_residuals_figure.py"),
        config=hydra_dependencies("conf/prefit_residuals/fig_outlier_rejection.yaml"),

    output:
        f"{PREFIT_RESIDUALS_FOLDER}/figures/outlier_rejection/outlier_rejection.pdf",
        f"{PREFIT_RESIDUALS_FOLDER}/figures/outlier_rejection/outlier_rejection.fig",

    params:
        config_name="prefit_residuals/fig_outlier_rejection",
        folder=f"{PREFIT_RESIDUALS_FOLDER}/figures/outlier_rejection",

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
            > {log} 2>&1
        """


rule write_prefit_residual_summary_table:
    """Pre-fit residual statistics per source, as an A&A table.

    One row per dataset, with the observation count and the RMS of each
    coordinate component side by side - the layout the Triton astrometry
    literature uses.

    The table reads the estimation stage's collection pair, not the pre-fit
    chapter's collections.  The chapter's collections never had outlier rejection
    applied, so they carry no ``rejected`` flag and ``accepted()`` would return
    every row - including the outliers the fit discarded.  That is a large error
    on a source with a few bad points (nm0003: 0.494" instead of 0.108"), so the
    table reads the pair that records the rejection.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/tables/prefit_residual_summary.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/write_estimation_table.yaml"),
        observations=f"{ESTIMATION_FOLDER}/prefit_residuals_observations.tudat",
        filtered_observations=f"{ESTIMATION_FOLDER}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{PREFIT_RESIDUALS_FOLDER}/tables/prefit_residual_summary.tex",

    params:
        folder=f"{PREFIT_RESIDUALS_FOLDER}/tables",
        table_config="conf/tables/prefit_residual_summary.yaml",
        output_name="prefit_residual_summary",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/write_prefit_residual_summary_table.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            output_name={params.output_name} \
            observations={input.observations} \
            filtered_observations={input.filtered_observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule write_gaia_transit_error_components_table:
    """Gaia random and systematic error components, as an A&A table.

    One row per scan-frame axis, with the pooled within-transit scatter (random)
    and the spread of the transit means (systematic).  This is the tabular
    counterpart of the ``gaia_transit_error_components`` figure; both read the
    same computation, so they cannot disagree.

    The table reads the estimation stage's collection pair rather than the
    chapter's own Gaia collection, so ``include_rejected: false`` can drop the
    rows the fit discarded.  The chapter's collection never had rejection applied
    and carries no ``rejected`` flag, so every row would contribute.
    """

    input:
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() below does not see it.
        "conf/tables/gaia_transit_error_components.yaml",
        script=python_dependencies("scripts/write_estimation_table.py"),
        config=hydra_dependencies("conf/write_estimation_table.yaml"),
        observations=f"{ESTIMATION_FOLDER}/prefit_residuals_observations.tudat",
        filtered_observations=f"{ESTIMATION_FOLDER}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        # A single writer style writes ``<name>.tex`` with no style suffix.
        f"{PREFIT_RESIDUALS_FOLDER}/tables/gaia_transit_error_components.tex",

    params:
        folder=f"{PREFIT_RESIDUALS_FOLDER}/tables",
        table_config="conf/tables/gaia_transit_error_components.yaml",
        output_name="gaia_transit_error_components",

    log:
        f"{PREFIT_RESIDUALS_FOLDER}/write_gaia_transit_error_components_table.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            output_name={params.output_name} \
            observations={input.observations} \
            filtered_observations={input.filtered_observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """


rule all_prefit_residuals:
    input:
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/{{source}}/prefit/observation_source.json",
            source=SOURCES,
        ),
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}/{{figure}}.pdf",
            figure=FIGURES,
        ),
        expand(
            f"{PREFIT_RESIDUALS_FOLDER}/figures/{{figure}}/{{figure}}.fig",
            figure=FIGURES,
        ),
        f"{PREFIT_RESIDUALS_FOLDER}/tables/prefit_residual_summary.tex",
        f"{PREFIT_RESIDUALS_FOLDER}/tables/gaia_transit_error_components.tex",
