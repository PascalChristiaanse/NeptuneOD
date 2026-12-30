""" Interior moon influence workflow

Investigate the effect of moons interior to Triton on the orbit of Triton.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

INTERIOR_MOON_INFLUENCE_FOLDER = "results/interior_moon_influence"

VARIANTS = [
    "prop_base",
    "prop_point_mass",
    # Same point-mass model, but the parent field GM is BODY8 - BODY801 (DE440
    # Triton) instead of BODY8 - Triton_Jacobson.  See
    # conf/dynamics/jacobson2009_point_mass_moons_de440_triton.yaml.
    "prop_point_mass_de440_triton",
    # "prop_ring_approximation",
    "prop_wang2023",
    # GM sweep: identical models, only Neptune's GM differs.  See
    # conf/dynamics/jacobson2009_gm_sweep.yaml for the bookkeeping.
    "prop_gm_planet_only",
    "prop_gm_planet_plus_inner_moons",
]

rule propagate_trajectory_interior_moons:
    input:
        python_dependencies("scripts/propagate_trajectory.py"),
        lambda wildcards: hydra_dependencies(
            f"conf/interior_moon_influence/{wildcards.variant}.yaml"
        ),

    output:
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat",

    wildcard_constraints:
        variant="|".join(VARIANTS),

    resources:
        mem_mb=3500,

    log:
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/propagate.log",

    shell:
        """
        {PYTHON} scripts/propagate_trajectory.py \
            --config-name interior_moon_influence/{wildcards.variant} \
            hydra.run.dir={INTERIOR_MOON_INFLUENCE_FOLDER}/{wildcards.variant} \
            > {log} 2>&1
        """



rule rsw_difference_interior_moons:
    """RSW separation of each variant minus the base variant over time."""

    input:
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/interior_moon_influence/fig_rsw_difference.yaml"),
        simulation_result=f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{VARIANTS[0]}/propagation_result.tudat",
        simulation_results=expand(
            f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat",
            variant=VARIANTS[1:],
        ),

    output:
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/figures/rsw_difference/interior_moon_influence_rsw_difference.pdf",

    params:
        results=",".join(
            f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{variant}/propagation_result.tudat"
            for variant in VARIANTS[1:]
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="interior_moon_influence_rsw_difference.pdf",

    resources:
        mem_mb=4000,

    log:
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/figures/rsw_difference/rsw_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name interior_moon_influence/fig_rsw_difference \
            hydra.run.dir={INTERIOR_MOON_INFLUENCE_FOLDER}/figures/rsw_difference \
            simulation_result={input.simulation_result} \
            +simulation_results=[{params.results}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule equinoctial_difference_interior_moons:
    """Propagated minus SPICE equinoctial elements, one line per variant."""

    input:
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies(
            "conf/interior_moon_influence/fig_equinoctial_difference.yaml"
        ),
        expand(
            f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat",
            variant=VARIANTS,
        ),

    output:
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/figures/equinoctial_difference/interior_moon_influence_equinoctial_difference.pdf",

    params:
        # Every variant's result, in VARIANTS order.  The figure config's
        # ``labels`` must list them in this same order.
        results=",".join(
            f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{variant}/propagation_result.tudat"
            for variant in VARIANTS
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="interior_moon_influence_equinoctial_difference.pdf",

    resources:
        mem_mb=4000,

    log:
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/figures/equinoctial_difference/equinoctial_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name interior_moon_influence/fig_equinoctial_difference \
            hydra.run.dir={INTERIOR_MOON_INFLUENCE_FOLDER}/figures/equinoctial_difference \
            +simulation_results=[{params.results}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule rsw_vs_spice_interior_moons:
    """RSW separation of every variant from the SPICE ephemeris, overlaid."""

    input:
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/interior_moon_influence/fig_rsw_vs_spice.yaml"),
        expand(
            f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat",
            variant=VARIANTS,
        ),

    output:
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/figures/rsw_vs_spice/interior_moon_influence_rsw_vs_spice.pdf",

    params:
        # Every variant's result, in VARIANTS order.  The figure config's
        # ``labels`` must list them in this same order.
        results=",".join(
            f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{variant}/propagation_result.tudat"
            for variant in VARIANTS
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="interior_moon_influence_rsw_vs_spice.pdf",

    resources:
        mem_mb=4000,

    log:
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/figures/rsw_vs_spice/rsw_vs_spice.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name interior_moon_influence/fig_rsw_vs_spice \
            hydra.run.dir={INTERIOR_MOON_INFLUENCE_FOLDER}/figures/rsw_vs_spice \
            +simulation_results=[{params.results}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule rsw_vs_spice_per_model_interior_moons:
    """RSW separation of one variant from the SPICE ephemeris, one figure per model.

    Same quantity as ``rsw_vs_spice_interior_moons``, but each variant gets its
    own figure written into that variant's result folder instead of one overlay.

    The figure gets its own ``hydra.run.dir`` under ``figures/`` rather than
    sharing the variant folder with the propagation.  ``initialize()`` writes
    ``config.yaml``, ``metadata.yaml``, ``conda_environment.yaml`` and
    ``run.log`` into the run directory, so two rules sharing one directory
    overwrite each other's provenance: the figure's config would replace the
    propagation's, and its ``run.log`` the propagation's.
    """

    input:
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/interior_moon_influence/fig_rsw_vs_spice_model.yaml"),
        simulation_result=f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat",

    output:
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/figures/rsw_vs_spice/interior_moon_influence_rsw_vs_spice_{{variant}}.pdf",

    wildcard_constraints:
        variant="|".join(VARIANTS),

    params:
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"interior_moon_influence_rsw_vs_spice_{wildcards.variant}.pdf"
        ),

    resources:
        mem_mb=2000,

    log:
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/figures/rsw_vs_spice/rsw_vs_spice.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name interior_moon_influence/fig_rsw_vs_spice_model \
            hydra.run.dir={INTERIOR_MOON_INFLUENCE_FOLDER}/{wildcards.variant}/figures/rsw_vs_spice \
            simulation_result={input.simulation_result} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


rule all_interior_moon_influence:
    input:
        expand(f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat", variant=VARIANTS),
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/figures/rsw_difference/interior_moon_influence_rsw_difference.pdf",
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/figures/equinoctial_difference/interior_moon_influence_equinoctial_difference.pdf",
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/figures/rsw_vs_spice/interior_moon_influence_rsw_vs_spice.pdf",
        expand(
            f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/figures/rsw_vs_spice/interior_moon_influence_rsw_vs_spice_{{variant}}.pdf",
            variant=VARIANTS,
        ),