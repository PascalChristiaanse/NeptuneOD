# Workflow rule format

**Scope:** how to write a `workflow/chapters/<stage>.smk` file and its `conf/<stage>/` configs, for every kind of rule the pipeline currently uses.
**Audience:** anyone adding a stage, or handing the pipeline over.

The document is organised as a **catalogue of rule kinds**. Each entry gives the shape, a real example from the repository, and the invariants that make it work. Read [§2](#2-anatomy-of-a-chapter-file) and [§3](#3-the-shared-invariants) first — they apply to every rule. Then jump to the kind you need.

---

## Table of contents

1. [Choosing a rule kind](#1-choosing-a-rule-kind)
2. [Anatomy of a chapter file](#2-anatomy-of-a-chapter-file)
3. [The shared invariants](#3-the-shared-invariants)
4. [Rule catalogue](#4-rule-catalogue)
   - [4.1 Observation collection](#41-observation-collection)
   - [4.2 Propagation](#42-propagation)
   - [4.3 Estimation](#43-estimation)
   - [4.4 Sweep enumeration](#44-sweep-enumeration)
   - [4.5 Validation](#45-validation)
   - [4.6 Simulation figure](#46-simulation-figure)
   - [4.7 Estimation figure](#47-estimation-figure)
   - [4.8 Residual figure](#48-residual-figure)
   - [4.9 Sweep figure](#49-sweep-figure)
   - [4.10 Table](#410-table)
   - [4.11 Analysis](#411-analysis)
   - [4.12 Rule reuse (`use rule`)](#412-rule-reuse-use-rule)
   - [4.13 Aggregate target (`all_`)](#413-aggregate-target-all_)
5. [The config side](#5-the-config-side)
6. [Checklist for a new chapter](#6-checklist-for-a-new-chapter)
7. [Validation](#7-validation)
8. [Known inconsistencies](#8-known-inconsistencies)

---

## 1. Choosing a rule kind

| You want to… | Kind | Section |
|---|---|---|
| build an observation collection from a dataset | Observation collection | [4.1](#41-observation-collection) |
| propagate a trajectory and save it | Propagation | [4.2](#42-propagation) |
| fit parameters to observations | Estimation | [4.3](#43-estimation) |
| run one job per row of a CSV truth table | Sweep enumeration | [4.4](#44-sweep-enumeration) |
| check integrator/interpolator settings | Validation | [4.5](#45-validation) |
| draw a trajectory figure | Simulation figure | [4.6](#46-simulation-figure) |
| draw a covariance/correlation figure | Estimation figure | [4.7](#47-estimation-figure) |
| draw a residual figure | Residual figure | [4.8](#48-residual-figure) |
| draw a specification curve | Sweep figure | [4.9](#49-sweep-figure) |
| write a LaTeX/CSV/Markdown table | Table | [4.10](#410-table) |
| summarise results and gate on a tolerance | Analysis | [4.11](#411-analysis) |
| run an existing rule on a cheaper dataset | Rule reuse | [4.12](#412-rule-reuse-use-rule) |
| declare what a chapter produces | Aggregate target | [4.13](#413-aggregate-target-all_) |

---

## 2. Anatomy of a chapter file

Every chapter file has the same five sections, in this order.

### 2.1 Module docstring

```python
""" Terrestrial planet influence workflow

Investigate the effect of the terrestrial planets on the orbit of Triton.
"""
```

1. `""" ` — opening quotes, **one space**, then the title in sentence case ending in ` workflow`.
2. A blank line.
3. One sentence stating the question, ending in a period.

The title is the stage name in prose, not the file name: `terrestrial_planet_influence.smk` → `Terrestrial planet influence workflow`.

A chapter that needs more explanation (a toy stage, a stage that reuses another's rules) adds further paragraphs **after** the one-sentence summary — see [`toy_parameter_sweep.smk`](../workflow/chapters/toy_parameter_sweep.smk) for the long form.

### 2.2 Imports

```python
from orbitdet.reproducibility import hydra_dependencies, python_dependencies
```

That is usually the only import. Add `import json`, `import pandas as pd` or `from snakemake.utils import Paramspace` only if the chapter enumerates something.

### 2.3 Stage folder

```python
TERRESTRIAL_PLANET_INFLUENCE_FOLDER = f"{RESULTS_ROOT}/terrestrial_planet_influence"
```

`<STAGE>_FOLDER`, upper snake case, matching the file stem. Every path in the chapter is built from it, so the stage can be deleted and regenerated in isolation.

`RESULTS_ROOT` comes from `results_root` in [`workflow/config.yaml`](../workflow/config.yaml), so the whole pipeline can be redirected. Two chapters still use a literal `"results/..."`; see [§8](#8-known-inconsistencies).

### 2.4 Module-level constants

Lists and mappings the rules share, each with a `#:` docstring comment:

```python
#: The dynamics models the initial state is fitted for.
DYNAMICS_MODELS = [
    "jacobson2009",
    "jacobson2009_point_mass_moons",
    # "jacobson2009_ring_approximation",
    "Wang2023",
]
```

- A disabled entry is **commented out, not deleted**, so the reason it was dropped stays visible.
- Commenting an entry out is enough to remove it from the DAG — `wildcard_constraints` and every `expand()` derive from the list.
- Constants needed by **two or more** chapters go in [`_common.smk`](../workflow/chapters/_common.smk) instead. That file sorts first in the `workflow/chapters/*.smk` glob, so its names are defined before any chapter that uses them.

### 2.5 Rules

One rule per job, in pipeline order, then the `all_` target last. See [§4](#4-rule-catalogue).

---

## 3. The shared invariants

These apply to **every** rule. Breaking one produces a pipeline that either fails at DAG-build time or silently produces stale results.

| # | Invariant | Why |
|---|---|---|
| 1 | `python_dependencies(...)` is an input of every rule that runs a script | Editing the script must re-run the rule |
| 2 | Every config is declared via `hydra_dependencies(...)`, never as a bare path | It follows the `defaults` chain, so editing a composed base invalidates every rule that uses it |
| 3 | `hydra_dependencies` is a `lambda` iff the path or the overrides depend on a wildcard | An eager call cannot see `{wildcards.variant}` |
| 4 | Every rule with a wildcard declares `wildcard_constraints` | Otherwise the DAG is unbounded |
| 5 | Every rule has a `log:` and every shell ends `> {log} 2>&1` | Output must be retrievable after the run |
| 6 | Every shell pins `hydra.run.dir` | Otherwise artifacts land in a timestamped folder |
| 7 | Two rules never share a `hydra.run.dir` | `initialize()` overwrites `config.yaml`, `metadata.yaml`, `conda_environment.yaml`, `run.log` |
| 8 | Everything the shell needs is a `params:` entry, not an f-string in the shell | `use rule ... with:` can only override `params`, so this is what makes a rule reusable |
| 9 | `all_<stage>` lists every artifact | Otherwise `rule all` silently skips work |
| 10 | The stage folder is a single constant | The stage must be deletable and regenerable in isolation |

### 3.1 Why `params` instead of f-strings

Compare these two shells:

```python
# Reusable: every value the shell needs is a param.
params:
    folder=PARAMETER_SWEEP_FOLDER,
    config_name=lambda wildcards: f"parameter_sweeps/fig_rsw_sweep_{wildcards.sweep_group}",
shell:
    """
    {PYTHON} scripts/plot_simulation_figure.py \
        --config-name {params.config_name} \
        hydra.run.dir={params.folder}/{wildcards.sweep_group} \
        > {log} 2>&1
    """
```

```python
# Not reusable: the config name is baked into the shell.
shell:
    """
    {PYTHON} scripts/plot_simulation_figure.py \
        --config-name parameter_sweeps/fig_rsw_sweep_{wildcards.sweep_group} \
        > {log} 2>&1
    """
```

Both work. Only the first can be overridden by [`use rule ... with:`](#412-rule-reuse-use-rule), because Snakemake lets you override `input`, `output`, `params`, `log` and `resources` — but **not** the shell body. The sweep rules are written the first way specifically so the toy chapter can reuse them.

### 3.2 Why `hydra_dependencies` and not a bare path

```python
# Correct: follows the config's defaults chain.
hydra_dependencies("conf/terrestrial_planet_influence/fig_rsw_difference.yaml")

# Wrong: only tracks the one file, so editing /figures/_simulation.yaml
# or /kernels/nep097.yaml does not re-run the rule.
"conf/terrestrial_planet_influence/fig_rsw_difference.yaml"
```

The one exception is a config named by a **plain key** rather than a `defaults` entry — a table config passed as `table_config=conf/tables/parameter_change.yaml`. `hydra_dependencies` cannot see those, so they are declared as bare paths with a comment saying why:

```python
input:
    python_dependencies("scripts/write_estimation_table.py"),
    hydra_dependencies("conf/write_estimation_table.yaml"),
    # The table config is named by a plain key rather than a defaults entry,
    # so hydra_dependencies() above does not see it.
    "conf/tables/parameter_change.yaml",
```

---

## 4. Rule catalogue

### 4.1 Observation collection

**Script:** `scripts/generate_observation_collection.py`
**Example:** [`initial_state_estimation.smk:31`](../workflow/chapters/initial_state_estimation.smk)

```python
rule generate_synthetic_observations:
    """Generate synthetic observations for the initial state estimation."""

    input:
        python_dependencies("scripts/generate_observation_collection.py"),
        hydra_dependencies("conf/initial_state_estimation/coll_synthetic_3d_point.yaml"),

    output:
        f"{INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat",
        f"{INITIAL_ESTIMATION_FOLDER}/prefit_standard_frame.parquet",

    params:
        # Everything the shell needs is a param, so the toy pipeline can reuse
        # this rule with ``use rule ... as ... with:`` instead of duplicating it.
        config_name="initial_state_estimation/coll_synthetic_3d_point",
        folder=INITIAL_ESTIMATION_FOLDER,
        observations="prefit_observations",
        standard_frame="prefit_standard_frame.parquet",

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/generate_synthetic_observations.log",

    shell:
        """
        {PYTHON} scripts/generate_observation_collection.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            output.observations={params.observations} \
            output.standard_frame={params.standard_frame} \
            > {log} 2>&1
        """
```

**Notes**

- Two outputs: the observation collection (`.tudat`) and the standard frame (`.parquet`). Both are consumed downstream, so both are declared.
- The output **names** are params, not literals, because the toy chapter overrides them.
- No wildcard, so `hydra_dependencies` is called eagerly.

---

### 4.2 Propagation

**Script:** `scripts/propagate_trajectory.py`
**Examples:** [`terrestrial_planet_influence.smk:15`](../workflow/chapters/terrestrial_planet_influence.smk), [`pole_comparison.smk:10`](../workflow/chapters/pole_comparison.smk)

The canonical variant-sweep form:

```python
rule propagate_trajectory_terrestrial_planet:
    """Propagate Triton once per terrestrial planet model."""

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
```

The single-config form, where the wildcard is a *model* rather than a config file:

```python
rule propagate_trajectory_pole_sweep:
    """Propagate Triton once per Neptune pole model."""

    input:
        python_dependencies("scripts/propagate_trajectory.py"),
        hydra_dependencies("conf/pole_comparison/prefit_propagation.yaml"),

    output:
        f"{POLE_COMPARISON_FOLDER}/{{pole_model}}/propagation_result.tudat",

    wildcard_constraints:
        pole_model="|".join(POLE_MODELS),

    shell:
        """
        {PYTHON} scripts/propagate_trajectory.py \
            --config-name pole_comparison/prefit_propagation \
            hydra.run.dir={POLE_COMPARISON_FOLDER}/{wildcards.pole_model} \
            bodies_to_create.Neptune.rotation_model.type={wildcards.pole_model} \
            > {log} 2>&1
        """
```

**Notes**

- One config file per variant → `lambda` + `hydra_dependencies`. One config for all variants, with the variant passed as an override → eager `hydra_dependencies`, and the override goes in the shell.
- `hydra.run.dir` is pinned to the variant's own folder, so each variant's artifacts and provenance stay together.
- The output is always `propagation_result.tudat` — that is the name `propagate_trajectory.py` writes.

---

### 4.3 Estimation

**Script:** `scripts/solve_estimation.py`
**Examples:** [`initial_state_estimation.smk:64`](../workflow/chapters/initial_state_estimation.smk), [`parameter_sweeps.smk:23`](../workflow/chapters/parameter_sweeps.smk)

```python
rule estimate_initial_state:
    """Fit the Triton initial state once per pole model and dynamics model.

    Both the pole model and the dynamics model change the geometry the
    observations are compared against, so every combination is a separate
    experiment rather than a repeat of the same one.
    """

    input:
        python_dependencies("scripts/solve_estimation.py"),
        lambda wildcards: hydra_dependencies(
            "conf/initial_state_estimation/estimation_pole_models.yaml",
            overrides=[
                f"dynamics={wildcards.dynamics_model}",
                f"kernels={KERNELS_FOR_DYNAMICS[wildcards.dynamics_model]}",
            ],
        ),
        f"{INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat",

    output:
        # ``touch()`` for the same reason as the sweep rule: a diverged fit
        # writes no artifacts, and the stage records the divergence instead.
        touch(
            f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimation_output.tudat"
        ),
        touch(
            f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/final_iteration_simulation_results.tudat"
        ),
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimation_log.log",

    wildcard_constraints:
        pole_model="|".join(POLE_MODELS),
        dynamics_model="|".join(DYNAMICS_MODELS),

    params:
        kernels=lambda wildcards: KERNELS_FOR_DYNAMICS[wildcards.dynamics_model],

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimate.log",

    shell:
        """
        {PYTHON} scripts/solve_estimation.py \
            --config-name initial_state_estimation/estimation_pole_models \
            hydra.run.dir={INITIAL_ESTIMATION_FOLDER}/{wildcards.pole_model}/{wildcards.dynamics_model} \
            observations={INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat \
            bodies_to_create.Neptune.rotation_model.type={wildcards.pole_model} \
            dynamics={wildcards.dynamics_model} \
            kernels={params.kernels} \
            > {log} 2>&1
        """
```

**Notes**

- **`touch()` on the artifacts.** A fit whose parameters are not separately observable diverges: the normal matrix is singular, the step explodes, and no artifacts are written. That is a property of the parameter set, not a pipeline failure, so the stage records it in `estimation_diverged.json` and `touch()` creates an empty placeholder for the declared outputs. Consumers check for the sidecar before loading, so a placeholder is never mistaken for a fit.
- **`estimation_log.log` is a real output, not a log.** The analysis stages read it to decide whether the fit converged, because the estimator reports that only in its own log.
- **`overrides=` on `hydra_dependencies`** is required when the rule selects a config group the top-level file does not default to. Without it, the base config's own default is tracked instead, and editing the swept file does not re-run the rule.
- **`final_iteration_simulation_results.tudat`** is the best iteration's propagated trajectory. The RSW figures decompose its dependent variables, so it is an output rather than a side effect.

---

### 4.4 Sweep enumeration

**Script:** `scripts/solve_estimation.py` (one job per CSV row)
**Example:** [`parameter_sweeps.smk:23`](../workflow/chapters/parameter_sweeps.smk)

A sweep is a wildcard over a **truth table** read from a CSV: one row per fit, one column per parameter, `True` meaning that fit estimates it.

```python
# In _common.smk, because two chapters read it.
SWEEP_GROUPS = ["gravity", "pole"]

SWEEP_PARAMSPACES = {
    group: Paramspace(
        pd.read_csv(f"conf/parameter_sweeps/{group}.csv"),
        filename_params="*",
        single_wildcard="sweep_spec",
        # ``~`` is Paramspace's default, but Hydra's override grammar rejects it.
        param_sep="-",
    )
    for group in SWEEP_GROUPS
}
```

```python
rule estimate_parameter_sweep:
    """Fit the Triton initial state for one parameter-combination specification."""

    input:
        python_dependencies("scripts/solve_estimation.py"),
        # The config is per sweep group, so the dependency is resolved from the
        # wildcard: editing the gravity config must not re-run the pole fits.
        lambda wildcards: hydra_dependencies(
            f"conf/{SWEEP_ESTIMATION_CONFIGS[wildcards.sweep_group]}.yaml"
        ),
        f"{INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat",

    output:
        touch(
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_output.tudat"
        ),
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_log.log",
        touch(
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/final_iteration_simulation_results.tudat"
        ),

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),
        sweep_spec=r"[A-Za-z0-9_-]+",

    params:
        # Resolved here rather than in the shell, which only knows wildcards.
        override=lambda wildcards: (
            "+estimation.parameters_to_estimate={"
            + ",".join(
                f"{key}:{str(value).lower()}"
                for key, value in {
                    "initial_state": True,
                    **SWEEP_PARAMSPACES[wildcards.sweep_group].instance(wildcards),
                }.items()
            )
            + "}"
        ),
        config_name=lambda wildcards: SWEEP_ESTIMATION_CONFIGS[wildcards.sweep_group],
        folder=PARAMETER_SWEEP_FOLDER,
        observations=f"{INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat",

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimate.log",

    shell:
        """
        {PYTHON} scripts/solve_estimation.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder}/{wildcards.sweep_group}/{wildcards.sweep_spec} \
            observations={params.observations} \
            '{params.override}' \
            > {log} 2>&1
        """
```

**Notes**

- **`Paramspace` collapses the CSV columns into one wildcard.** `single_wildcard="sweep_spec"` means the row `neptune_GM=True, triton_GM=False, neptune_j2_j4=False` becomes the single string `neptune_GM-True_triton_GM-False_neptune_j2_j4-False`. `param_sep="-"` is required because Hydra's override grammar rejects Paramspace's default `~`.
- **`sweep_spec` is constrained by a regex, not a list.** The list lives in the CSV, so `r"[A-Za-z0-9_-]+"` is the constraint; the enumeration comes from `SWEEP_PARAMSPACES[group].instance_patterns` in the `all_` rule.
- **The Hydra override is built in `params`.** The shell only knows wildcards, so the truth-table row is turned into `+estimation.parameters_to_estimate={...}` in Python.
- **One config per group.** A shared config would make every edit re-run both groups, because the config is a declared input.

---

### 4.5 Validation

**Scripts:** `scripts/validate_integrator.py`, `scripts/analyse_validation.py`
**Example:** [`dynamics_validation.smk`](../workflow/chapters/dynamics_validation.smk)

A validation stage is a sweep whose rows are `(dynamics_model, integrator_type, timestep, strategy)`, plus an analysis rule that **gates** on a tolerance.

```python
rule validate_integrator:
    """Validate one dynamics model at one timestep by Richardson extrapolation."""

    input:
        python_dependencies("scripts/validate_integrator.py"),
        lambda wildcards: hydra_dependencies(
            "conf/dynamics_validation/validate_integrator.yaml",
            overrides=[
                f"dynamics={_sweep_value(wildcards, 'dynamics_model')}",
                f"kernels={KERNELS_FOR_DYNAMICS[_sweep_value(wildcards, 'dynamics_model')]}",
            ],
        ),

    output:
        f"{DYNAMICS_VALIDATION_FOLDER}/{{sweep_spec}}/validation_results.npz",
        f"{DYNAMICS_VALIDATION_FOLDER}/{{sweep_spec}}/validation_metadata.json",

    wildcard_constraints:
        sweep_spec=r"[A-Za-z0-9_-]+",

    params:
        dynamics_model=lambda wildcards: _sweep_value(wildcards, "dynamics_model"),
        integrator_type=lambda wildcards: _sweep_value(wildcards, "integrator_type"),
        timestep=lambda wildcards: _sweep_value(wildcards, "timestep"),
        strategy=lambda wildcards: _sweep_value(wildcards, "strategy"),
        kernels=lambda wildcards: KERNELS_FOR_DYNAMICS[
            _sweep_value(wildcards, "dynamics_model")
        ],

    log:
        f"{DYNAMICS_VALIDATION_FOLDER}/{{sweep_spec}}/validate.log",

    shell:
        """
        {PYTHON} scripts/validate_integrator.py \
            --config-name dynamics_validation/validate_integrator \
            hydra.run.dir={DYNAMICS_VALIDATION_FOLDER}/{wildcards.sweep_spec} \
            dynamics={params.dynamics_model} \
            kernels={params.kernels} \
            dynamics_model={params.dynamics_model} \
            integrator.type={params.integrator_type} \
            validation.timestep={params.timestep} \
            validation.strategy={params.strategy} \
            > {log} 2>&1
        """
```

**Notes**

- **A helper reads the CSV row.** `_sweep_value(wildcards, column)` returns one column of the row the wildcard selects, so the shell never parses the spec string.
- **The analysis rule is the gate.** `analyse_validation` fails the stage if any timestep's position RMS exceeds the configured reference line, so an under-resolved model cannot silently pass. A gate belongs in an analysis rule, not in the sweep rule — the sweep rule must be able to run every row.
- **Derived lists come from the CSV.** `DYNAMICS_MODELS` and `INTEGRATOR_TYPES` are computed from `INTEGRATOR_SWEEP`, not hand-written, so adding a row to the CSV is enough.

---

### 4.6 Simulation figure

**Script:** `scripts/plot_simulation_figure.py`
**Examples:** [`terrestrial_planet_influence.smk`](../workflow/chapters/terrestrial_planet_influence.smk), [`interior_moon_influence.smk`](../workflow/chapters/interior_moon_influence.smk), [`pole_comparison.smk`](../workflow/chapters/pole_comparison.smk)

Four archetypes, each a fixed combination of plotter, inputs and label count. Pick the one that answers the question; do not invent a fifth without adding a plotter.

| Archetype | `plotter` | Reads | `labels` count |
|---|---|---|---|
| `rsw_difference_<stage>` | `RSWDistanceDifference` | `simulation_result` (reference) + `simulation_results` (comparisons) | one per **comparison** = `len(VARIANTS) - 1` |
| `equinoctial_difference_<stage>` | `DifferencedDependentVariablesPerResult` | `simulation_results` | one per **result** = `len(VARIANTS)` |
| `rsw_vs_spice_<stage>` | `RSWDistanceComparison` | `simulation_results` | one per **result** = `len(VARIANTS)` |
| `rsw_vs_spice_per_model_<stage>` | `RSWDistance` | `simulation_result` | none |

#### 4.6.1 `rsw_difference_<stage>` — each variant minus the baseline

Answers: *how much does this model change the trajectory relative to the baseline?*

```python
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
        f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/rsw_difference.pdf",

    params:
        results=",".join(
            f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{variant}/propagation_result.tudat"
            for variant in VARIANTS[1:]
        ),

    log:
        f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/rsw_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name terrestrial_planet_influence/fig_rsw_difference \
            hydra.run.dir={TERRESTRIAL_PLANET_INFLUENCE_FOLDER} \
            simulation_result={input.simulation_result} \
            +simulation_results=[{params.results}] \
            > {log} 2>&1
        """
```

`VARIANTS[0]` is the reference; `VARIANTS[1:]` are the comparisons. The shell passes **both** keys.

#### 4.6.2 `equinoctial_difference_<stage>` — propagated minus SPICE, one line per variant

Answers: *how wrong is each model against the ephemeris, in orbital elements?*

```python
rule equinoctial_difference_terrestrial_planets:
    """Propagated minus SPICE equinoctial elements, one line per variant."""

    input:
        python_dependencies("scripts/plot_simulation_figure.py"),
        hydra_dependencies(
            "conf/terrestrial_planet_influence/fig_equinoctial_difference.yaml"
        ),
        expand(
            f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat",
            variant=VARIANTS,
        ),

    output:
        f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/equinoctial_difference.pdf",

    params:
        # Every variant's result, in VARIANTS order.  The figure config's
        # ``labels`` must list them in this same order.
        results=",".join(
            f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{variant}/propagation_result.tudat"
            for variant in VARIANTS
        ),

    log:
        f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/equinoctial_difference.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name terrestrial_planet_influence/fig_equinoctial_difference \
            hydra.run.dir={TERRESTRIAL_PLANET_INFLUENCE_FOLDER} \
            +simulation_results=[{params.results}] \
            > {log} 2>&1
        """
```

The difference is computed **inside each result** from two saved dependent variables, so no reference result is passed. The figure config selects the two variables by index:

```yaml
dependent_variable_index: 5            # modified_equinoctial_state(Triton, Neptune)
comparison_dependent_variable_index: 4 # modified_equinoctial_state(Triton Spice, Neptune)
```

#### 4.6.3 `rsw_vs_spice_<stage>` — every variant against SPICE, overlaid

Answers: *which model tracks the ephemeris best?*

Identical rule shape to 4.6.2, but the plotter is `RSWDistanceComparison` and the config names a single `dependent_variable_index` (the `relative_position(Triton Spice, Triton)` variable, which is already "SPICE minus propagated").

#### 4.6.4 `rsw_vs_spice_per_model_<stage>` — one figure per variant

Answers: *how is this particular model wrong?* — the same quantity as 4.6.3, but decomposed per variant instead of overlaid.

```python
rule rsw_vs_spice_per_model_interior_moons:
    """RSW separation of one variant from the SPICE ephemeris, one figure per model.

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
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/figures/rsw_vs_spice/rsw_vs_spice.pdf",

    wildcard_constraints:
        variant="|".join(VARIANTS),

    log:
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/figures/rsw_vs_spice/rsw_vs_spice.log",

    shell:
        """
        {PYTHON} scripts/plot_simulation_figure.py \
            --config-name interior_moon_influence/fig_rsw_vs_spice_model \
            hydra.run.dir={INTERIOR_MOON_INFLUENCE_FOLDER}/{wildcards.variant}/figures/rsw_vs_spice \
            simulation_result={input.simulation_result} \
            > {log} 2>&1
        """
```

**The `figures/` subdirectory is mandatory here.** Any rule that writes into a folder another rule already owns must get its own subdirectory, or it destroys the other rule's provenance.

#### 4.6.5 Overriding a static `output_file`

A figure config names its output with a static `output_file`. When one rule draws **several** figures from one config, the rule must override it so each file matches its declared output:

```python
params:
    results=",".join(...),
    # The plotter names its output from the config's ``output_file``, which
    # is static.  Override it so the file matches the declared output.
    output_file=lambda wildcards: (
        f"rsw_initial_state_two_poles_{wildcards.dynamics_model}.pdf"
    ),

shell:
    """
    {PYTHON} scripts/plot_simulation_figure.py \
        --config-name initial_state_estimation/fig_rsw_initial_state_two_poles \
        hydra.run.dir={INITIAL_ESTIMATION_FOLDER} \
        +simulation_results=[{params.results}] \
        output_file={params.output_file} \
        > {log} 2>&1
    """
```

#### 4.6.6 `allow_missing=True`

When a figure overlays results that may not exist — because a fit diverged, or because a variant is disabled — `expand()` needs `allow_missing=True`, or the DAG fails to build:

```python
input:
    expand(
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/final_iteration_simulation_results.tudat",
        pole_model=POLE_MODELS,
        allow_missing=True,
    ),
```

The plotter drops the missing results and their labels together, so the remaining curves stay correctly labelled.

---

### 4.7 Estimation figure

**Script:** `scripts/plot_estimation_figure.py`
**Examples:** [`initial_state_estimation.smk:216`](../workflow/chapters/initial_state_estimation.smk), [`parameter_sweeps.smk:207`](../workflow/chapters/parameter_sweeps.smk), [`gm_sweep.smk:183`](../workflow/chapters/gm_sweep.smk)

```python
rule rsw_correlations:
    """RSW covariance/correlation corner plot for each pole model's initial state estimate.

    The plotter rotates the covariance into the RSW frame, so it rebuilds the
    system of bodies.  The stage config composes the estimation config and the
    rule overrides the pole model, so the frame is the one the fit used.
    """

    input:
        python_dependencies("scripts/plot_estimation_figure.py"),
        # The figure config is the root config, so hydra_dependencies() sees the
        # experiment it composes as well as the figure's own keys.
        lambda wildcards: hydra_dependencies(
            f"conf/initial_state_estimation/fig_rsw_correlations_{wildcards.pole_model}.yaml",
            overrides=[
                f"dynamics={wildcards.dynamics_model}",
                f"kernels={KERNELS_FOR_DYNAMICS[wildcards.dynamics_model]}",
            ],
        ),
        estimation_output=f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimation_output.tudat",

    output:
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/rsw_correlations.pdf",

    wildcard_constraints:
        pole_model="|".join(POLE_MODELS),
        dynamics_model="|".join(DYNAMICS_MODELS),

    params:
        kernels=lambda wildcards: KERNELS_FOR_DYNAMICS[wildcards.dynamics_model],
        # The plotter names its output from the config's ``output_file``, which
        # is static.  Override it so the file matches the declared output.
        output_file="rsw_correlations.pdf",

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/rsw_correlations.log",

    shell:
        """
        {PYTHON} scripts/plot_estimation_figure.py \
            --config-name initial_state_estimation/fig_rsw_correlations_{wildcards.pole_model} \
            hydra.run.dir={INITIAL_ESTIMATION_FOLDER}/{wildcards.pole_model}/{wildcards.dynamics_model} \
            estimation_output={input.estimation_output} \
            bodies_to_create.Neptune.rotation_model.type={wildcards.pole_model} \
            dynamics={wildcards.dynamics_model} \
            kernels={params.kernels} \
            output_file={params.output_file} \
            > {log} 2>&1
        """
```

**Notes**

- **The figure config composes the experiment, not `/figures/_base`.** A covariance figure rotates into the RSW frame, so it needs the exact system of bodies the fit used. Composing `/initial_state_estimation: estimation_pole_models` brings the environment; composing `/figures/_simulation` as well would be a duplicate `/logging` and Hydra would reject it.
- **The rule repeats the experiment's overrides.** Because the config composes the experiment, the rule must pass the same `dynamics=` and `kernels=` overrides the fit used, or the frame is built from a different model.
- **`parameter_names` is optional.** A figure for a known parameter set lists them; a figure for a sweep group omits them, because every specification estimates a different set and the plotter pads the remaining blocks.

---

### 4.8 Residual figure

**Script:** `scripts/plot_residuals_figure.py`
**Example:** [`chapter_5.smk:60`](../workflow/chapters/chapter_5.smk)

```python
rule plot_radec_prefit_residuals_spice:
    """RA/Dec pre-fit residuals per observatory, with histograms."""

    input:
        f"{STAGE}/prefit_spice/observations.tudat",
        f"{STAGE}/prefit_spice/standard_frame.parquet",
        hydra_dependencies("conf/chapter_5/fig_radec_prefit_residuals_spice.yaml"),
        python_dependencies("scripts/plot_residuals_figure.py"),

    output:
        f"{STAGE}/figures/radec_prefit_residuals_spice/prefit_residuals_spice.pdf",
        f"{STAGE}/figures/radec_prefit_residuals_spice/prefit_residuals_spice.fig",

    log:
        f"{STAGE}/plot_radec_prefit_residuals_spice.log",

    shell:
        """
        {PYTHON} scripts/plot_residuals_figure.py \
            --config-name chapter_5/fig_radec_prefit_residuals_spice \
            hydra.run.dir={STAGE}/figures/radec_prefit_residuals_spice \
            observations={input[0]} \
            standard_frame={input[1]} \
            > {log} 2>&1
        """
```

**Notes**

- **Two inputs, referenced positionally.** `{input[0]}` and `{input[1]}` are the observation collection and the standard frame. Naming them (`observations=`, `standard_frame=`) is clearer when the input list is long; positional is acceptable when it is short and the order is obvious.
- **The `.fig` pickle is declared as an output here.** Every plotter writes both a `.pdf` and a `.fig` (see `BasePlot.publish`), but only this rule declares the `.fig`. Declaring it is the correct form — an undeclared output is invisible to Snakemake and can be silently stale. See [§8](#8-known-inconsistencies).
- **The figure gets its own `figures/<name>/` directory**, for the same provenance reason as [4.6.4](#464-rsw_vs_spice_per_model_stage--one-figure-per-variant).

---

### 4.9 Sweep figure

**Script:** `scripts/plot_sweep_figure.py`
**Example:** [`parameter_sweeps.smk:164`](../workflow/chapters/parameter_sweeps.smk)

```python
rule plot_parameter_sweep:
    """Draw the specification curve of one sweep group.

    The figure is the truth table and the residual RMS of the same fits, aligned
    row by row and sorted by RMS.  It reads the comparison table rather than the
    estimation outputs, so the figure and the table cannot disagree about what a
    fit did.  Fits that did not converge are kept and marked.
    """

    input:
        python_dependencies("scripts/plot_sweep_figure.py"),
        lambda wildcards: hydra_dependencies(
            f"conf/parameter_sweeps/fig_specification_curve_{wildcards.sweep_group}.yaml"
        ),
        sweep_table=f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_group}}_sweep_comparison.csv",

    output:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/specification_curve_{{sweep_group}}.pdf",

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),

    params:
        folder=PARAMETER_SWEEP_FOLDER,
        config_name=lambda wildcards: (
            f"parameter_sweeps/fig_specification_curve_{wildcards.sweep_group}"
        ),

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/specification_curve.log",

    shell:
        """
        {PYTHON} scripts/plot_sweep_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder}/{wildcards.sweep_group} \
            sweep_table={input.sweep_table} \
            > {log} 2>&1
        """
```

**Notes**

- **It reads the comparison table, not the fits.** The table is written by the [analysis rule](#411-analysis), so the figure and the table cannot disagree about what a fit did.
- **The figure config is a root config** composing `/figures/_sweep`, which supplies `/figures/_base` (logging, seed, run dir).

---

### 4.10 Table

**Script:** `scripts/write_estimation_table.py`
**Examples:** [`initial_state_estimation.smk:267`](../workflow/chapters/initial_state_estimation.smk), [`gm_sweep.smk:60`](../workflow/chapters/gm_sweep.smk)

Single-fit table:

```python
rule parameter_change_table:
    """Initial vs final parameter table for each pole model's initial state estimate."""

    input:
        python_dependencies("scripts/write_estimation_table.py"),
        hydra_dependencies("conf/write_estimation_table.yaml"),
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() above does not see it.
        "conf/tables/parameter_change.yaml",
        estimation_output=f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimation_output.tudat",

    output:
        # One LaTeX file per style the table config names (booktabs and aa).
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/parameter_change_booktabs.tex",
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/parameter_change_aa.tex",

    wildcard_constraints:
        pole_model="|".join(POLE_MODELS),
        dynamics_model="|".join(DYNAMICS_MODELS),

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/parameter_change.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            hydra.run.dir={INITIAL_ESTIMATION_FOLDER}/{wildcards.pole_model}/{wildcards.dynamics_model} \
            table_config=conf/tables/parameter_change.yaml \
            estimation_output={input.estimation_output} \
            output_name=parameter_change \
            > {log} 2>&1
        """
```

Comparison table (one row per fit):

```python
rule gm_goodness_of_fit_table:
    """Residual RMS and per-RSW-component maximum error for every GM-sweep fit."""

    input:
        python_dependencies("scripts/write_estimation_table.py"),
        hydra_dependencies("conf/write_estimation_table.yaml"),
        "conf/tables/gm_goodness_of_fit.yaml",
        observations=f"{INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat",
        estimation_outputs=expand(
            f"{PARAMETER_SWEEP_FOLDER}/gravity/{{spec}}/estimation_output.tudat",
            spec=[BASELINE_SPEC, *GM_SETS.values()],
        ),

    output:
        f"{GM_SWEEP_FOLDER}/goodness_of_fit_booktabs.tex",
        f"{GM_SWEEP_FOLDER}/goodness_of_fit_aa.tex",

    params:
        # One ``label=path`` override per fit, in the row order the table shows.
        outputs=[f"+estimation_outputs.{slug}={path}" for slug, path in _fit_paths().items()],

    log:
        f"{GM_SWEEP_FOLDER}/goodness_of_fit.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            hydra.run.dir={GM_SWEEP_FOLDER} \
            table_config=conf/tables/gm_goodness_of_fit.yaml \
            observations={input.observations} \
            {params.outputs} \
            > {log} 2>&1
        """
```

**Notes**

- **One `.tex` output per style.** `TABLE_STYLES` in [`_common.smk`](../workflow/chapters/_common.smk) lists `["booktabs", "aa"]`, and the table config's `writer.styles` must match. The rule declares both files.
- **`output_name`** overrides the table config's `output_file` stem. A rule that writes the same table once per model sets it so the files do not overwrite each other.
- **A comparison table takes `estimation_outputs`, not `estimation_output`.** The keys are Hydra override paths, so they cannot contain spaces — hence the slug → label mapping in the table config's `labels:` block.
- **`parameter_names`** is passed as an override when the parameter vector is longer than the six Cartesian elements and the names depend on which parameters the fit estimated.

---

### 4.11 Analysis

**Script:** `scripts/analyse_parameter_sweep.py`, `scripts/analyse_validation.py`
**Examples:** [`parameter_sweeps.smk:103`](../workflow/chapters/parameter_sweeps.smk), [`dynamics_validation.smk:158`](../workflow/chapters/dynamics_validation.smk)

An analysis rule reads many results and writes a summary — a table, a JSON verdict, or a family figure — and may **fail the stage** on a tolerance.

```python
rule analyse_parameter_sweep:
    """Compare every fit of one sweep group in a single table.

    The table lists every specification of the group, in truth-table order,
    with the convergence verdict read from each fit's solver log and the
    residual RMS of its best iteration.  A specification whose fit produced no
    output is still listed, as not converged, so a missing fit is visible rather
    than absent.
    """

    input:
        python_dependencies("scripts/analyse_parameter_sweep.py"),
        hydra_dependencies("conf/analyse_parameter_sweep.yaml"),
        "conf/tables/sweep_comparison.yaml",
        lambda wildcards: f"conf/parameter_sweeps/{wildcards.sweep_group}.csv",
        estimation_outputs=lambda wildcards: expand(
            f"{PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{{sweep_spec}}/estimation_output.tudat",
            sweep_spec=list(SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns),
        ),
        estimation_logs=lambda wildcards: expand(
            f"{PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/{{sweep_spec}}/estimation_log.log",
            sweep_spec=list(SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns),
        ),

    output:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_group}}_sweep_comparison.csv",
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_group}}_sweep_comparison.md",
        # One LaTeX file per style.  The style is expanded here rather than
        # left as a wildcard: the rule's wildcard is the group, and a second
        # wildcard in the output would have to be filled by the caller.
        [
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_group}}_sweep_comparison_{style}.tex"
            for style in TABLE_STYLES
        ],

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),

    params:
        # Everything the shell needs is a param, so the toy pipeline can reuse
        # this rule with ``use rule ... as ... with:`` instead of duplicating it.
        folder=PARAMETER_SWEEP_FOLDER,
        table_config="conf/tables/sweep_comparison.yaml",
        sweep_csv=lambda wildcards: f"conf/parameter_sweeps/{wildcards.sweep_group}.csv",

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/analyse.log",

    shell:
        """
        {PYTHON} scripts/analyse_parameter_sweep.py \
            hydra.run.dir={params.folder}/{wildcards.sweep_group} \
            sweep_group={wildcards.sweep_group} \
            sweep_dir={params.folder}/{wildcards.sweep_group} \
            table_config={params.table_config} \
            sweep_csv={params.sweep_csv} \
            output_name={wildcards.sweep_group}_sweep_comparison \
            > {log} 2>&1
        """
```

**Notes**

- **The style list is expanded in `output:`, not left as a wildcard.** The rule's wildcard is the group; a second wildcard in the output would have to be filled by the caller, which no caller does.
- **A missing fit is still listed.** The analysis reads the solver logs, so a specification whose fit produced no output appears as "not converged" rather than vanishing from the table.
- **A gate belongs here.** `analyse_validation` fails the stage when a tolerance is exceeded. The sweep rule must be able to run every row; only the analysis knows what "good enough" means.

---

### 4.12 Rule reuse (`use rule`)

**Example:** [`toy_parameter_sweep.smk`](../workflow/chapters/toy_parameter_sweep.smk)

A toy chapter runs the real rules on a cheaper dataset. It **reuses** them rather than reimplementing them, so a toy run cannot pass while the real rule is broken.

```python
use rule estimate_parameter_sweep as estimate_toy_parameter_sweep with:
    input:
        python_dependencies("scripts/solve_estimation.py"),
        hydra_dependencies(f"conf/{TOY_ESTIMATION_CONFIG}.yaml"),
        f"{TOY_INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat",
    output:
        touch(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_output.tudat"
        ),
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_log.log",
        touch(
            f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/final_iteration_simulation_results.tudat"
        ),
    params:
        override=lambda wildcards: (...),
        config_name=TOY_ESTIMATION_CONFIG,
        folder=TOY_PARAMETER_SWEEP_FOLDER,
        observations=f"{TOY_INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat",
    log:
        f"{TOY_PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimate.log",
```

**Notes**

- **Only `input`, `output`, `params`, `log` and `resources` can be overridden.** The shell body, the wildcard constraints and the rule's docstring are inherited. This is why [§3.1](#31-why-params-instead-of-f-strings) insists that everything the shell needs is a param.
- **`as <new_name>` is mandatory.** Two rules cannot share a name, and the toy rule must be distinguishable in the DAG.
- **The toy chapter must not re-declare the constants it inherits.** `SWEEP_GROUPS`, `SWEEP_PARAMSPACES` and `TABLE_STYLES` come from [`_common.smk`](../workflow/chapters/_common.smk); the toy chapter only declares its own folder and config names.
- **The reused rule must be defined before the `use rule`.** Chapters are included in sorted order, so `toy_parameter_sweep.smk` (t) comes after `parameter_sweeps.smk` (p) — but a chapter whose name sorts earlier would need the rule moved to `_common.smk` or renamed.

---

### 4.13 Aggregate target (`all_`)

**Example:** [`terrestrial_planet_influence.smk:112`](../workflow/chapters/terrestrial_planet_influence.smk)

```python
rule all_terrestrial_planet_influence:
    input:
        expand(
            f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/{{variant}}/propagation_result.tudat",
            variant=VARIANTS,
        ),
        f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/rsw_difference.pdf",
        f"{TERRESTRIAL_PLANET_INFLUENCE_FOLDER}/equinoctial_difference.pdf",
```

**Notes**

- Named `all_<stage>`, matching the file stem.
- Lists **every** artifact the chapter produces — the per-variant results via `expand()`, then each figure.
- No docstring, no `log`, no `shell`. It is a target, not a job.
- This is the rule `workflow/Snakefile`'s `rule all` references. **Adding the chapter file is not enough** — you must add `rules.all_<stage>.input` to that list.
- A chapter may use `rules.<rule>.output` instead of repeating paths, as [`chapter_5.smk`](../workflow/chapters/chapter_5.smk) does. Repeating the paths is preferred: it makes the target readable without opening the rules.

---

## 5. The config side

### 5.1 `README.md`

```markdown
# Chapter 5.3: Influence of the terrestrial planets
This section investigates the influence of the terrestrial planets on the orbit of Triton
```

Two lines: the thesis section number and title, then the question. This is what makes the folder findable when someone is looking for "the section about X".

### 5.2 `prop_base.yaml` — the baseline

```yaml
# @package _global_

defaults:
  - /dynamics: jacobson2009
  - /kernels: nep097
  - /logging: default
  - _self_

integrator:
  type: "BulirschStoer"
  maximum_number_of_steps: 8
  fixed_step_size: 60000

seed: 42

start_date: 1900-1-1T12:00:00
end_date: 2100-1-1T12:00:00
initial_epoch: 1900-01-01T12:00:00

hydra:
  run:
    dir: results/${hydra.job.name}/${now:%Y-%m-%d_%H-%M-%S}
  job:
    chdir: false

propagation:
  set_integrated_result: true

dependent_variables:
  - type: keplerian_state
    body: "Triton Spice"
    central_body: "Neptune"
  # ...
```

- **`# @package _global_` is required.** Without it Hydra nests the file's keys under the config group name and the rule's `--config-name` cannot find them.
- **`_self_` goes last** in `defaults`, so the file's own keys win over the composed groups.
- **`dependent_variables` order is a contract.** The figure configs select by index, so appending a variable is safe but reordering or inserting one silently changes every figure. If you must change the order, update every `dependent_variable_index` in `conf/<stage>/fig_*.yaml` in the same commit.
- **`hydra.run.dir` here is only a fallback** for a standalone run; the rule always overrides it.

### 5.3 `prop_<variant>.yaml` — one override per variant

```yaml
# @package _global_

defaults:
  - /terrestrial_planet_influence/prop_base
  - override /dynamics: jacobson2009_point_mass_terrestrial
  - _self_
```

- Compose the stage's own `prop_base`, then `override` only the config groups that differ.
- **`override` is required** when replacing a group already selected by `prop_base`; a plain entry would be a duplicate-group error.
- **Do not repeat keys that `prop_base` already sets.** If the variant uses the same dates, it does not restate them.
- Add `override /kernels: <set>` only when the dynamics model needs a different kernel set (e.g. the inner-moon models need `nep098` for Hippocamp).

### 5.4 `fig_<figure>.yaml` — one per figure rule

```yaml
# @package _global_

# Figure config for ``scripts/plot_simulation_figure.py``.
#
# This file is a Hydra root config: the rules select it with
# ``--config-name terrestrial_planet_influence/fig_rsw_difference``.
#
# The plotter resolves body radii from the kernel pool, so it needs the kernels.

defaults:
  - /figures/_simulation
  - _self_
plotter: RSWDistanceDifference
central_body: Neptune
# The relative-position dependent variable, in the order declared by
# conf/terrestrial_planet_influence/prop_base.yaml:
#   2 relative_position(Triton Spice, Triton)
dependent_variable_index: 2
output_file: "rsw_difference.pdf"
labels:
  # One entry per comparison result, in the order the rule passes them:
  # every variant except the base, which is the reference.
  - "Point-mass terrestrial planets - base"
```

- **The header comment block is part of the pattern.** It names the script, states that the file is a root config, gives the `--config-name` the rule uses, and explains the kernel dependency.
- **`defaults: /figures/_simulation`** brings in `/kernels`, `/figures/_base` (logging, seed, run dir) and the artifact defaults. A figure that composes an *experiment* config instead must **not** also compose `_simulation` — Hydra rejects the duplicate `/logging`.
- **`output_file`** names the PDF. It is what the rule's `output:` must match, unless the rule overrides it ([§4.6.5](#465-overriding-a-static-output_file)).
- **`labels`** is positional. Its length and order are dictated by the archetype ([§4.6](#46-simulation-figure)). When a variant is commented out of `VARIANTS`, its label must be commented out here too — and the comment should say so:

```yaml
labels:
  - "Base"
  - "Point-mass moons"
  # - "Ring approximation"
  - "Wang et al. (2023)"
```

- **`suptitle`** uses `{body1}`, `{body2}`, `{central_body}` placeholders filled by the plotter. Do not hard-code body names.

### 5.5 `conf/tables/<table>.yaml`

A table config names its producer class, its columns, and its writer:

```yaml
table: "EstimationParameterTable"
output_file: "parameter_change"

columns:
  - "parameter"
  - "initial"
  - "final"

writer:
  styles:
    - "booktabs"
    - "aa"
  caption: "Initial and final parameter values."
  label: "tab:parameter_change"
  headers:
    parameter: "Parameter"
  formats:
    parameter: "math"
    initial: ".6e"
  alignments:
    parameter: "l"
```

- **`writer.styles` must match `TABLE_STYLES`** in [`_common.smk`](../workflow/chapters/_common.smk), because the rule declares one output per style.
- **`labels:`** maps a slug to a display name for a comparison table. The slug is the Hydra override key, so it cannot contain spaces.
- **`parameter_names` is not set here** when the names depend on which parameters a fit estimated — the rule passes them as an override.

---

## 6. Checklist for a new chapter

**Files**

- [ ] `workflow/chapters/<stage>.smk` — docstring, imports, `<STAGE>_FOLDER`, constants, rules, `all_<stage>`
- [ ] `conf/<stage>/README.md` — thesis section number and question
- [ ] `conf/<stage>/prop_base.yaml` — `# @package _global_`, `defaults` ending in `_self_`, `dependent_variables`
- [ ] `conf/<stage>/prop_<variant>.yaml` — one per non-base variant, `override` only what differs
- [ ] `conf/<stage>/fig_<figure>.yaml` — one per figure rule, with the header comment block
- [ ] `conf/tables/<table>.yaml` — one per table rule

**Wiring**

- [ ] `rules.all_<stage>.input` added to `rule all` in [`workflow/Snakefile`](../workflow/Snakefile)
- [ ] Launch target added to [`.vscode/launch.json`](../.vscode/launch.json) (copy the `Snakemake: <stage> (all)` block)
- [ ] Any new dynamics model added to `conf/dynamics/` and, if it needs a different kernel set, to `KERNELS_FOR_DYNAMICS` in [`initial_state_estimation.smk`](../workflow/chapters/initial_state_estimation.smk)

**Consistency**

- [ ] `VARIANTS[0]` is the baseline
- [ ] Every `labels` list has the count its archetype requires, in `VARIANTS` order
- [ ] Commented-out variants are commented out in **both** `VARIANTS` and the matching `labels`
- [ ] No two rules share a `hydra.run.dir`
- [ ] Everything the shell needs is a `params:` entry
- [ ] `all_<stage>` lists every artifact

---

## 7. Validation

The dry run is the real test: `hydra_dependencies` composes every config at DAG-build time, so a stale `--config-name`, a moved YAML or a missing `override` fails immediately rather than at run time.

```bash
# The chapter builds
snakemake --snakefile workflow/Snakefile -n all_<stage> --cores 4

# The whole pipeline still builds
snakemake --snakefile workflow/Snakefile -n all --cores 4
```

Check the job counts in the output. For a chapter with `N` variants and `F` figure rules, expect roughly `N` propagation jobs plus one per figure (or `N` for the per-model archetype). A count that is too low means a rule is unreachable; too high means a wildcard is over-matching.

To confirm a rule actually runs, execute its shell command by hand against an existing artifact:

```bash
python scripts/plot_simulation_figure.py \
    --config-name <stage>/fig_rsw_difference \
    hydra.run.dir=/tmp/check \
    simulation_result=results/<stage>/prop_base/propagation_result.tudat \
    "+simulation_results=[results/<stage>/prop_<variant>/propagation_result.tudat]"
```

---

## 8. Known inconsistencies

Places where the existing chapters do not follow this document. Fix them when you touch the file; do not copy them into a new chapter.

1. **Literal stage folders.** `interior_moon_influence.smk` and `terrestrial_planet_influence.smk` write `"results/<stage>"` instead of `f"{RESULTS_ROOT}/<stage>"`. Every other chapter uses `RESULTS_ROOT`, which honours `results_root` in `workflow/config.yaml`. Use the `RESULTS_ROOT` form.

2. **Missing docstrings.** The propagation rule in `interior_moon_influence.smk`, `terrestrial_planet_influence.smk` and `pole_comparison.smk` has no docstring, while every other rule does. Add one.

3. **Redundant variant overrides.** `conf/interior_moon_influence/prop_point_mass.yaml` and `prop_wang2023.yaml` restate `start_date`, `end_date` and `initial_epoch`, which `prop_base.yaml` already sets to the same values. `conf/terrestrial_planet_influence/prop_point_mass_terrestrial.yaml` is the correct form: only the `override` entries.

4. **Undeclared `.fig` outputs.** Every plotter writes a `.fig` pickle alongside the PDF (`BasePlot.publish`), but only `chapter_5.smk` declares it. The other figure rules declare only the `.pdf`, so the pickle is invisible to Snakemake and can be stale. Declare both, as `chapter_5.smk` does.

5. **`chapter_5.smk` predates the format.** It has no module docstring, uses `STAGE` instead of `<STAGE>_FOLDER`, has no rule docstrings, and its `all_chapter_5` uses `rules.<rule>.output` instead of listing paths. It is the one chapter that should be rewritten to match this document.

6. **`_common.smk` is not a chapter.** It declares no rules and exists only to define constants before the chapters that use them. Do not add rules to it.
