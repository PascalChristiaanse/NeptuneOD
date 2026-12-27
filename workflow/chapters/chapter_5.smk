# Groundbased observations investigation

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

STAGE = f"{RESULTS_ROOT}/chapter_5"

# Generate observation collection 

rule gen_modern_ground_based_astrometry:
    input:
        hydra_dependencies("conf/chapter_5/gen_modern_ground_based_astrometry.yaml"),
        python_dependencies("scripts/generate_observation_collection.py"),
    
    output:
        f"{STAGE}/modern_ground_based_astrometry.tudat",
        f"{STAGE}/modern_ground_based_astrometry.parquet",
    
    log:
        f"{STAGE}/observation_collection.log"

    shell:
        """
        {PYTHON} scripts/generate_observation_collection.py \
            --config-name chapter_5/gen_modern_ground_based_astrometry \
            +output.observations=modern_ground_based_astrometry \
            +output.standard_frame=modern_ground_based_astrometry.parquet\
            hydra.run.dir={STAGE} \
            > {log} 2>&1
        """

##### PREFIT #####

# Generate prefits wrt spice
rule calc_prefit_residuals_spice:
    input:
        f"{STAGE}/modern_ground_based_astrometry.tudat",
        f"{STAGE}/modern_ground_based_astrometry.parquet",
        python_dependencies("scripts/prefit_residuals.py"),
        hydra_dependencies("conf/chapter_5/calc_prefit_residuals_spice.yaml"),

    output:
        f"{STAGE}/prefit_spice/observations.tudat",
        f"{STAGE}/prefit_spice/standard_frame.parquet",
        f"{STAGE}/prefit_spice/observation_source.json",
    log:
        f"{STAGE}/calc_prefit_residuals_spice.log"
    
    shell:
        """
        {PYTHON} scripts/prefit_residuals.py \
            --config-name chapter_5/calc_prefit_residuals_spice \
            hydra.run.dir={STAGE}/prefit_spice \
            > {log} 2>&1
        """

        
# Generate prefits wrt propagation

# prefit residuals per observatory grouped by observation type wrt spice and propagation with histograms
rule plot_radec_prefit_residuals_spice:
    input:
        f"{STAGE}/prefit_spice/observations.tudat",
        f"{STAGE}/prefit_spice/standard_frame.parquet",
        hydra_dependencies("conf/chapter_5/fig_radec_prefit_residuals_spice.yaml"),
        python_dependencies("scripts/plot_residuals_figure.py"),
    output:
        f"{STAGE}/figures/radec_prefit_residuals_spice/chapter_5_prefit_residuals_spice.pdf",
        f"{STAGE}/figures/radec_prefit_residuals_spice/chapter_5_prefit_residuals_spice.fig",

    params:
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="chapter_5_prefit_residuals_spice.pdf",

    log:
        f"{STAGE}/plot_radec_prefit_residuals_spice.log"
    
    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name chapter_5/fig_radec_prefit_residuals_spice \
            hydra.run.dir={STAGE}/figures/radec_prefit_residuals_spice \
            observations={input[0]} \
            standard_frame={input[1]} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """
# prefit heat Scatter jointplot with histogram plot 

##### FIT #####
# RMS per iteration
# table of estimated parameter values: prefit, postfit, abs and rel difference 


##### POSTFIT #####
# postfit RSWN wrt nep097
# postfit uncertainties
# postfit residuals radec
# postfit residuals scatter with joint plot histograms
# covariance ellipses/correlation
# normalized residuals
# table with general residual statistics:
#   Residual RMS
#   chi**2/nu reduced chi squared
#   mean residual
#   Ljung-box test score

# Weighting scheme variant comparison table with
#   RMSE
#   Max E
#   Cost
#   WRMSE in RSWN (True/Formal error, where truth is nep097)

rule all_chapter_5:
    input:
        rules.gen_modern_ground_based_astrometry.output,
        rules.calc_prefit_residuals_spice.output,
        rules.plot_radec_prefit_residuals_spice.output