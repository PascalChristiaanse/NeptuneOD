""" Terrestrial planet influence workflow

Investigate the effect of the terrestrial planets on the orbit of Triton.
"""

from orbitdet.reproducibility import hydra_dependencies, python_dependencies

TERRESTRIAL_PLANET_INFLUENCE_FOLDER = "results/terrestrial_planet_influence"

VARIANTS = [
    "prop_base",
    "prop_point_mass_terrestrial",
]

rule propagate_trajectory_terrestrial_planet:
    input:
        python_dependencies("scripts/propagate_trajectory.py"),
        lambda wildcards: hydra_dependencies(
            f"conf/terrestrial_planet_influence/{wildcards.variant}.yaml"
        ),

    output:
        f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat",

    wildcard_constraints:
        variant="|".join(VARIANTS),

    log:
        f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{{variant}}/propagate.log",

    shell:
        """
        {PYTHON} scripts/propagate_trajectory.py \
            --config-name terrestrial_planet_influence/{wildcards.variant} \
            hydra.run.dir={TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{wildcards.variant} \
            > {log} 2>&1
        """


rule rsw_difference_terrestrial_planets:
    """RSW separation of each variant minus the base variant over time."""

    input:
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies("conf/terrestrial_planet_influence/fig_rsw_difference.yaml"),
        simulation_result=f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{VARIANTS[0]}/propagation_result.tudat",
        simulation_results=expand(
            f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat",
            variant=VARIANTS[1:],
        ),

    output:
        f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/figures/rsw_difference/terrestrial_planet_influence_rsw_difference.pdf",

    params:
        results=",".join(
            f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{variant}/propagation_result.tudat"
            for variant in VARIANTS[1:]
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="terrestrial_planet_influence_rsw_difference.pdf",

    log:
        f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/figures/rsw_difference/rsw_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name terrestrial_planet_influence/fig_rsw_difference \
            hydra.run.dir={TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/figures/rsw_difference \
            simulation_result={input.simulation_result} \
            +simulation_results=[{params.results}] \
            +output_file={params.output_file} \
            > {log} 2>&1
        """


# rule equinoctial_difference_terrestrial_planets:
#     """Propagated minus SPICE equinoctial elements, one line per variant."""

#     input:
#         python_dependencies("scripts/plot_simulation_figure.py"),
#         hydra_dependencies(
#             "conf/terrestrial_planet_influence/fig_equinoctial_difference.yaml"
#         ),
#         expand(
#             f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat",
#             variant=VARIANTS,
#         ),

#     output:
#         f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/equinoctial_difference.pdf",

#     params:
#         # Every variant's result, in VARIANTS order.  The figure config's
#         # ``labels`` must list them in this same order.
#         results=",".join(
#             f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{variant}/propagation_result.tudat"
#             for variant in VARIANTS
#         ),

#     log:
#         f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/equinoctial_difference.log",

#     shell:
#         """
#         {PYTHON} scripts/plot_simulation_figure.py \
#             --config-name terrestrial_planet_influence/fig_equinoctial_difference \
#             hydra.run.dir={TERRESTRIAL_PLANET_INFLUENCE_FOLDER} \
#             +simulation_results=[{params.results}] \
#             > {log} 2>&1
#         """


rule all_terrestrial_planet_influence:
    input:
        expand(
            f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat",
            variant=VARIANTS,
        ),
        f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/figures/rsw_difference/terrestrial_planet_influence_rsw_difference.pdf",
        # f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/equinoctial_difference.pdf",
