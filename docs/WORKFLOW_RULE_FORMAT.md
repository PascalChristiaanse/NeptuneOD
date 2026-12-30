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
     - [4.1.1 Subsetting an existing collection](#411-subsetting-an-existing-collection)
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
| take a slice of an existing collection | Observation collection | [4.1.1](#411-subsetting-an-existing-collection) |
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
- A list of figure names is a list of **folder names**, not file names. The rule prefixes the stage when it builds the output path ([§4.6.5](#465-naming-the-output-from-the-rule)), so the constant stays short and the prefix is written once.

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
| 11 | Every figure is `<stage>_<figure>[_<wildcard>].pdf` under `figures/<figure>/`, and the rule passes it as `+output_file=` | The figures are uploaded as one flat folder, so the stage prefix is the only thing keeping two chapters' `rsw_difference` apart |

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

The one exception is a config named by a **plain key** rather than a `defaults` entry — a table config passed as `table_config=conf/initial_state_estimation/table_parameter_change.yaml`. `hydra_dependencies` cannot see those, so they are declared as bare paths with a comment saying why:

```python
input:
    python_dependencies("scripts/write_estimation_table.py"),
    hydra_dependencies("conf/<stage>/write_<table>.yaml"),
    # The table config is named by a plain key rather than a defaults entry,
    # so hydra_dependencies() above does not see it.
    "conf/initial_state_estimation/table_parameter_change.yaml",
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

#### 4.1.1 Subsetting an existing collection

**Script:** `scripts/subset_observation_collection.py`
**Example:** [`final_ephemeris.smk:528`](../workflow/chapters/final_ephemeris.smk)

A figure that must show one class of observation needs a collection holding that
class only, because the residual plotters draw every row they are given. When the
collection has already been through a stage that *removes* observations — outlier
rejection, most importantly — the slice must be taken from that collection rather
than rebuilt from the dataset configs: a rebuilt collection never saw the
rejection, so it still holds the observations the fit discarded.

```python
rule subset_postfit_observations:
    """Take the collection of one source out of the fit's post-rejection collection."""

    input:
        script=python_dependencies("scripts/subset_observation_collection.py"),
        config=lambda wildcards: hydra_dependencies(
            f"conf/final_ephemeris/subset_postfit_{wildcards.source}.yaml"
        ),
        observations=f"{ESTIMATION_FOLDER}/filtered_observations.tudat",
        standard_frame=f"{COLLECTION_FOLDER}/standard_frame.parquet",

    output:
        f"{POSTFIT_FOLDER}/{{source}}/observations.tudat",
        f"{POSTFIT_FOLDER}/{{source}}/standard_frame.parquet",

    wildcard_constraints:
        source="|".join(SOURCES),

    params:
        config_name=lambda wildcards: f"final_ephemeris/subset_postfit_{wildcards.source}",
        folder=lambda wildcards: f"{POSTFIT_FOLDER}/{wildcards.source}",

    log:
        f"{POSTFIT_FOLDER}/{{source}}/subset_observations.log",

    shell:
        """
        {PYTHON} scripts/subset_observation_collection.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            observations={input.observations} \
            standard_frame={input.standard_frame} \
            > {log} 2>&1
        """
```

The subset config carries the row predicate as a pandas query over the standard
frame:

```yaml
select: "data_source == 'nsdb'"
```

**Notes**

- **Two inputs, both required.** The collection is the data; the frame is what
  says which rows belong to which set. The stage remaps
  `observation_set_index` onto the subset's own set order, so the two artifacts
  still rebuild an `ObservationAccess` together.
- **The predicate is a config key, not a shell override.** A query string
  contains spaces and quotes, which Hydra's override grammar does not accept
  unquoted; keeping it in the config avoids the quoting entirely.
- **No environment, no kernels.** Subsetting is pure data manipulation, so the
  stage is cheap and cannot fail on SPICE.
- A set whose observations are all selected is reused as it is, so its residuals
  and weights survive untouched; a partly selected set is rebuilt from the
  selected epochs.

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
**Examples:** [`initial_state_estimation.smk:64`](../workflow/chapters/initial_state_estimation.smk), [`parameter_sweeps.smk:64`](../workflow/chapters/parameter_sweeps.smk)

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
**Example:** [`parameter_sweeps.smk:64`](../workflow/chapters/parameter_sweeps.smk)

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

- **`Paramspace` collapses the CSV columns into one wildcard.** `single_wildcard="sweep_spec"` means the row `neptune_GM=True, triton_GM=False, neptune_j2_j4=False` becomes the single string `muN-True_muT-False_j2j4-False`. `param_sep="-"` is required because Hydra's override grammar rejects Paramspace's default `~`.
- **The wildcard is abbreviated, the CSV is not.** The CSV columns are the Hydra config keys under `estimation.parameters_to_estimate`, so they stay descriptive; `orbitdet.sweep_slugs.PARAMETER_SLUGS` maps each to a short file-name token and `slugify_columns` renames the frame before the `Paramspace` is built. Spelling the keys out made the pole group's all-false folder 160 characters, and the figure name that repeats it overran the 150-character limit of the flat figure upload. `sweep_parameters()` translates a wildcard back to config keys, so the estimation override is unchanged.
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
        f"{INTERIOR_MOON_INFLUENCE_FOLDER}/{{variant}}/figures/rsw_vs_spice/"
        f"interior_moon_influence_rsw_vs_spice_{{variant}}.pdf",

    wildcard_constraints:
        variant="|".join(VARIANTS),

    params:
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"interior_moon_influence_rsw_vs_spice_{wildcards.variant}.pdf"
        ),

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
```

**The `figures/` subdirectory is mandatory here.** Any rule that writes into a folder another rule already owns must get its own subdirectory, or it destroys the other rule's provenance. The wildcard goes into the *file name* as well as the folder, because the flat upload flattens the folders away ([§4.6.5](#465-naming-the-output-from-the-rule)).

#### 4.6.5 Naming the output from the rule

A figure config does **not** name its output. The rule owns the name, so there is one place to look and no precedence question between a config key and a rule override:

```python
output:
    f"{INITIAL_ESTIMATION_FOLDER}/figures/rsw_initial_state_two_poles/"
    f"initial_state_estimation_rsw_initial_state_two_poles_{{dynamics_model}}.pdf",

params:
    results=",".join(...),
    # The plotter names its output from ``output_file``, which the figure
    # config no longer sets: the rule owns the name so the file is unique
    # across the flat figure upload.
    output_file=lambda wildcards: (
        f"initial_state_estimation_rsw_initial_state_two_poles_{wildcards.dynamics_model}.pdf"
    ),

shell:
    """
    {PYTHON} scripts/plot_simulation_figure.py \
        --config-name initial_state_estimation/fig_rsw_initial_state_two_poles \
        hydra.run.dir={INITIAL_ESTIMATION_FOLDER}/figures/rsw_initial_state_two_poles \
        +simulation_results=[{params.results}] \
        +output_file={params.output_file} \
        > {log} 2>&1
    """
```

- **`+output_file=` is required, not `output_file=`.** The key is absent from the config, so Hydra rejects a plain override with *"Could not override 'output_file'"*.
- **The name is `<stage>_<figure>[_<wildcard>].pdf`.** The figures are uploaded as one flat folder, so the stage prefix is what keeps two chapters' `rsw_difference` apart.
- **The plotter falls back to the config stem** when no `output_file` is given, which is why a standalone run still works.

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
**Examples:** [`initial_state_estimation.smk:216`](../workflow/chapters/initial_state_estimation.smk), [`parameter_sweeps.smk:260`](../workflow/chapters/parameter_sweeps.smk), [`gm_sweep.smk:183`](../workflow/chapters/gm_sweep.smk)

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
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/figures/rsw_correlations/"
        f"initial_state_estimation_rsw_correlations_{{pole_model}}_{{dynamics_model}}.pdf",

    wildcard_constraints:
        pole_model="|".join(POLE_MODELS),
        dynamics_model="|".join(DYNAMICS_MODELS),

    params:
        kernels=lambda wildcards: KERNELS_FOR_DYNAMICS[wildcards.dynamics_model],
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"initial_state_estimation_rsw_correlations_"
            f"{wildcards.pole_model}_{wildcards.dynamics_model}.pdf"
        ),

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/figures/rsw_correlations/rsw_correlations.log",

    shell:
        """
        {PYTHON} scripts/plot_estimation_figure.py \
            --config-name initial_state_estimation/fig_rsw_correlations_{wildcards.pole_model} \
            hydra.run.dir={INITIAL_ESTIMATION_FOLDER}/{wildcards.pole_model}/{wildcards.dynamics_model}/figures/rsw_correlations \
            estimation_output={input.estimation_output} \
            bodies_to_create.Neptune.rotation_model.type={wildcards.pole_model} \
            dynamics={wildcards.dynamics_model} \
            kernels={params.kernels} \
            +output_file={params.output_file} \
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
        f"{STAGE}/figures/radec_prefit_residuals_spice/chapter_5_prefit_residuals_spice.pdf",
        f"{STAGE}/figures/radec_prefit_residuals_spice/chapter_5_prefit_residuals_spice.fig",

    params:
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file="chapter_5_prefit_residuals_spice.pdf",

    log:
        f"{STAGE}/plot_radec_prefit_residuals_spice.log",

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
```

**Notes**

- **Two inputs, referenced positionally.** `{input[0]}` and `{input[1]}` are the observation collection and the standard frame. Naming them (`observations=`, `standard_frame=`) is clearer when the input list is long; positional is acceptable when it is short and the order is obvious.
- **The `.fig` pickle is declared as an output here.** Every plotter writes both a `.pdf` and a `.fig` (see `BasePlot.publish`). Declaring both is the correct form — an undeclared output is invisible to Snakemake and can be silently stale. See [§8](#8-known-inconsistencies).
- **The figure gets its own `figures/<name>/` directory**, for the same provenance reason as [4.6.4](#464-rsw_vs_spice_per_model_stage--one-figure-per-variant).
- **`group_by` picks what a series is.** Any standard-frame column works, so one plotter draws "per observatory" (`observatory_code`, the default), "per source" (`source_set_id`) or "per coordinate kind" without new code. Two figures over the same residuals that differ only in `group_by` are two rules and two configs, not one rule with a wildcard: they answer different questions and are read side by side.
- **`group_labels` names the series when the grouping value is an identifier.** Grouping by `source_set_id` would otherwise print `nm0008` in the legend. The mapping is keyed by the column's value, and a figure composes the shared `conf/tables/_source_labels.yaml` rather than repeating it, so the figure and the tables cannot disagree about what a source is called:

  ```yaml
  defaults:
    - /figures/_residuals
    - /tables/_source_labels
    - _self_

  group_by: "source_set_id"
  group_labels: ${source_labels}
  ```

  That file is written for LaTeX (`Walker \& Harrington`), because the tables emit it verbatim; the plotter undoes those escapes for the legend unless `text.usetex` is on. A value with no entry falls back to the column's own rendering, so a partial mapping is allowed. See [`final_ephemeris.smk`](../workflow/chapters/final_ephemeris.smk) `plot_postfit_radec_ground_based_by_source` for the worked example.
- **`marker_by` adds a second encoding channel.** `group_by` picks the colour and `marker_by` the marker shape, and the two are resolved independently: two series that share a `group_by` value share a colour, two that share a `marker_by` value share a marker. A series is therefore one *combination* of the two columns, and the figure carries one legend per channel, stacked below the axes, because a single legend cannot say which channel a row belongs to:

  ```yaml
  group_by: "observatory_code"   # colour
  marker_by: "source_set_id"     # marker shape
  legend:
    titles:
      group_by: "Observatory"
      marker_by: "Source"
  ```

  Without `marker_by` the marker cycles with the series index, which is the historical single-channel behaviour.
- **Give the colour channel the column with fewer values.** A palette has to supply one distinguishable colour per value, while the marker cycle can repeat shapes across colours. The ground-based collection has eight stations and twenty-two sources, so the station is the colour and the source the marker; the reverse would need twenty-two colours and would leave the eight stations sharing shapes.
- **Markers repeat across colours, never within one.** Two series that share a colour are told apart by their marker alone, so a repeat *within* a colour makes them indistinguishable, while a repeat *across* colours is harmless because the colour already separates them. The assignment is a greedy graph colouring: each `marker_by` value takes the first shape no other value sharing one of its colour groups has taken. A value that spans several colour groups (a source observed from two stations) keeps one shape everywhere, so the marker legend stays exact. Values are visited in sorted order, so the assignment is stable across runs and independent of draw order.
- **The marker legend draws each entry in its station's colour.** Because the shape alone repeats, a black marker legend would show five identical bullets for five different sources. Each entry carries the colour of the station it was observed from, which is the pair the reader has to combine anyway; a source observed from several stations shows the first one's colour.
- **`select` slices the rows, and a wildcard supplies the value.** A figure that must show one class of observation names a pandas query in `select`; the plotter applies it to the standard frame before grouping, so the slice decides which series exist. Writing the query against a config key lets one rule draw one figure per value:

  ```yaml
  observatory: "689"
  select: "observatory_code == '${observatory}'"
  titles:
    suptitle: "${oc.select:observatory_labels.${observatory},${observatory}} Pre-Fit Residuals for {target_name}"
  ```

  The rule passes `observatory='{wildcards.observatory}'` and constrains the wildcard to the values that exist. Three details matter:

  - **Quote the override.** `observatory=689` is an integer, and Hydra cannot interpolate an integer as a config key (`InterpolationResolutionError`). The same quoting is needed in `hydra_dependencies(..., overrides=[...])`, or the dependency list is composed for the wrong station.
  - **Quote the value inside the query.** `observatory_code` is a string column, so `observatory_code == 083` is a number comparison and matches nothing.
  - **`oc.select` gives the fallback.** `${observatory_labels.${observatory}}` raises `InterpolationKeyError` for a code the label file does not name; `oc.select` returns the second argument instead, so an unlabelled station still produces a figure.

  The figure name carries the wildcard (`..._by_observatory_{observatory}.pdf`), so it cannot go in the chapter's plain figure list: that list is expanded into one path per name. Keep a separate list and expand it over both the figure names and the wildcard values. See [`prefit_residuals.smk`](../workflow/chapters/prefit_residuals.smk) `plot_radec_prefit_residuals_ground_based_by_observatory` for the worked example.
- **A wildcard list may need narrowing per plotter.** The same station list drives every per-station figure, but the plotters do not all accept the same input: `ResidualDensity` estimates a kernel density, which needs at least two points per cluster, and raises when every cluster is that small. Kyiv's single observation therefore cannot be contoured, so the density figures are expanded over a filtered list (`DENSITY_OBSERVATORIES`) and their rule constrains its wildcard to it, while the plotters that draw a lone point happily keep the full list. Splitting the list is cheaper than making every plotter tolerate a degenerate cluster, and it keeps the failure out of the DAG instead of in a log.
- **`styling.fill` switches the density contours and the marginals together.** Filled contours of several clusters overplot each other and the colours mix into one patch, so a figure that compares many datasets sets `fill: false` and `hist_element: "step"` to draw outlines only. The nesting of the iso-proportions still reads as density, and the individual shapes stay separable however many datasets there are. The overview figure keeps the filled contours, where the cluster is the station and there are fewer of them.
- **`styling.levels` takes a count or an explicit list of iso-proportions.** A count (`levels: 8`) spaces that many contours evenly between `thresh` and 1, so which contour is which depends on the sample and two figures cannot be compared. A list fixes them: the sigma bands are the enclosed mass of a 2D Gaussian, `1 - exp(-k²/2)`, i.e. 39.3 % / 86.5 % / 98.9 % for 1/2/3 sigma. `orbitdet.visualization.residual_density.SIGMA_ISO_PROPORTIONS` holds the numbers and `_sigma_levels([1, 2, 3])` returns them ascending, so a config can write the bands it wants rather than the fractions.
- **`axes.limits: contours` scales the axes to the contours, not the data.** A dataset can hold a few points far outside its bulk, and matplotlib's data-driven limits then stretch the axes until the contours — which describe the bulk — shrink into a patch in the middle of the figure. The box is taken from the drawn contour paths and padded by `axes.limits_pad` of the larger span, so a wide cloud and a tall one get the same visual margin. The marginals share their axes with the joint, so they narrow to the same window. `axes.limits: auto` (the default) keeps matplotlib's own limits, which is what the overview figure wants: there the outliers are the point.
- **`styling.mean_marker` draws a scatter point at each cluster's mean.** The centre of a cloud is otherwise only readable by tracing the innermost contour, which is ambiguous when the contours are outlines. The point is small and half transparent with a contrasting edge: it marks the centre without competing with the contours it sits on. It is not labelled, because the legend already names the cluster and a second entry per cluster would double it. It is drawn in the joint axes only — the marginals carry the fitted curves, not the means.
- **`styling.marginal` picks what the marginal axes draw.** `"hist"` bins the sample, so its shape moves with `n_bins` and a sparse cluster reads as a few tall bars. `"gaussian"` fits a normal to each cluster and draws the curve: the same shape whatever the binning, and its width is the cluster's own scatter, which is what makes two datasets' spreads comparable. The fit is the sample mean and standard deviation, because the marginals are drawn as densities and the normal's density is parameterised by exactly those two moments. A cluster with fewer than two points or no spread has no curve and is skipped.
- **A plotter that colours by a continuous variable must recolour its legend.** `ResidualScatter` colours every point by its epoch on `styling.cmap`, so a legend proxy built from the axes' handles carries the colour of the first point of its cluster — one arbitrary date, which reads as if the series were that colour. Such a plotter passes `color_by_palette=True` (and the plotted `frame`) to `_figure_legend`, which builds the entries from the palette instead. The marker shape is what identifies a series there, so the shape is kept and only the colour is replaced. This is why the scatter figures set `styling.palette` even though the points themselves are coloured by `styling.cmap`: the palette is the legend's, not the data's.

---

### 4.9 Sweep figure

**Script:** `scripts/plot_sweep_figure.py`
**Example:** [`parameter_sweeps.smk:209`](../workflow/chapters/parameter_sweeps.smk)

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
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/specification_curve/"
        f"parameter_sweeps_specification_curve_{{sweep_group}}.pdf",

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),

    params:
        # Everything the shell needs is a param, so the toy pipeline can reuse
        # this rule with ``use rule ... as ... with:`` instead of duplicating it.
        folder=PARAMETER_SWEEP_FOLDER,
        config_name=lambda wildcards: (
            f"parameter_sweeps/fig_specification_curve_{wildcards.sweep_group}"
        ),
        # The plotter names its output from ``output_file``, which the figure
        # config no longer sets: the rule owns the name so the file is unique
        # across the flat figure upload.
        output_file=lambda wildcards: (
            f"parameter_sweeps_specification_curve_{wildcards.sweep_group}.pdf"
        ),

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/figures/specification_curve/specification_curve.log",

    shell:
        """
        {PYTHON} scripts/plot_sweep_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder}/{wildcards.sweep_group}/figures/specification_curve \
            sweep_table={input.sweep_table} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """
```

**Notes**

- **It reads the comparison table, not the fits.** The table is written by the [analysis rule](#411-analysis), so the figure and the table cannot disagree about what a fit did.
- **The figure config is a root config** composing `/figures/_sweep`, which supplies `/figures/_base` (logging, seed, run dir).
- **The wildcard is in the file name as well as the folder**, because the flat upload flattens the folders away ([§4.6.5](#465-naming-the-output-from-the-rule)).

---

### 4.10 Table

**Script:** `scripts/write_estimation_table.py`
**Examples:** [`initial_state_estimation.smk:267`](../workflow/chapters/initial_state_estimation.smk), [`gm_sweep.smk:60`](../workflow/chapters/gm_sweep.smk)

Single-fit table:

```python
rule write_parameter_change:
    """Initial vs final parameter table for each pole model's initial state estimate."""

    input:
        python_dependencies("scripts/write_estimation_table.py"),
        hydra_dependencies("conf/<stage>/write_<table>.yaml"),
        # The table config is named by a plain key rather than a defaults entry,
        # so hydra_dependencies() above does not see it.
        "conf/initial_state_estimation/table_parameter_change.yaml",
        estimation_output=f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/estimation_output.tudat",

    output:
        # The script always writes CSV and Markdown, plus one LaTeX file per
        # style the table config names (booktabs and aa).
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change/parameter_change.csv",
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change/parameter_change.md",
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change/parameter_change_booktabs.tex",
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change/parameter_change_aa.tex",

    wildcard_constraints:
        pole_model="|".join(POLE_MODELS),
        dynamics_model="|".join(DYNAMICS_MODELS),

    params:
        folder=f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change",
        table_config="conf/initial_state_estimation/table_parameter_change.yaml",
        output_name="parameter_change",

    log:
        f"{INITIAL_ESTIMATION_FOLDER}/{{pole_model}}/{{dynamics_model}}/tables/parameter_change/parameter_change.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            estimation_output={input.estimation_output} \
            output_name={params.output_name} \
            > {log} 2>&1
        """
```

Comparison table (one row per fit):

```python
rule write_gm_goodness_of_fit:
    """Residual RMS and per-RSW-component maximum error for every GM-sweep fit."""

    input:
        python_dependencies("scripts/write_estimation_table.py"),
        hydra_dependencies("conf/<stage>/write_<table>.yaml"),
        "conf/gm_sweep/table_gm_goodness_of_fit.yaml",
        observations=f"{INITIAL_ESTIMATION_FOLDER}/prefit_observations.tudat",
        estimation_outputs=expand(
            f"{PARAMETER_SWEEP_FOLDER}/gravity/{{spec}}/estimation_output.tudat",
            spec=[BASELINE_SPEC, *GM_SETS.values()],
        ),

    output:
        f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit/gm_goodness_of_fit.csv",
        f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit/gm_goodness_of_fit.md",
        f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit/gm_goodness_of_fit_booktabs.tex",
        f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit/gm_goodness_of_fit_aa.tex",

    params:
        folder=f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit",
        table_config="conf/gm_sweep/table_gm_goodness_of_fit.yaml",
        output_name="gm_goodness_of_fit",
        # One ``label=path`` override per fit, in the row order the table shows.
        outputs=[f"+estimation_outputs.{slug}={path}" for slug, path in _fit_paths().items()],

    log:
        f"{GM_SWEEP_FOLDER}/tables/gm_goodness_of_fit/gm_goodness_of_fit.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            hydra.run.dir={params.folder} \
            table_config={params.table_config} \
            observations={input.observations} \
            output_name={params.output_name} \
            {params.outputs} \
            > {log} 2>&1
        """
```

**Notes**

- **The table gets its own run directory.** `hydra.run.dir` is `<STAGE>_FOLDER>/tables/<table>`, never a folder another rule writes to. `initialize()` writes `config.yaml`, `metadata.yaml`, `conda_environment.yaml` and `run.log` into the run directory, so a shared directory destroys the other rule's provenance.
- **Declare every output.** The script always writes `.csv` and `.md`, plus one `.tex` per style. An undeclared file is invisible to Snakemake and can go stale.
- **One `.tex` output per style.** `TABLE_STYLES` in [`_common.smk`](../workflow/chapters/_common.smk) lists `["booktabs", "aa"]`, and the table config's `writer.styles` must match. The rule declares both files.
- **`output_name`** is the table's name, so the rule, the config stem and the file stem agree. A rule that writes the same table once per model appends the wildcard, so the files do not overwrite each other.
- **A comparison table takes `estimation_outputs`, not `estimation_output`.** The keys are Hydra override paths, so they cannot contain spaces — hence the slug → label mapping in the table config's `labels:` block.
- **`parameter_names`** is passed as an override when the parameter vector is longer than the six Cartesian elements and the names depend on which parameters the fit estimated.
- **The table config names a row source, not a producer class.** `source:` selects a function from `ROW_SOURCES`; `group_by:` says what one row is; `columns:` lists the column classes. See [§5.5](#55-conftablestableyaml).

---

### 4.11 Analysis

**Script:** `scripts/analyse_parameter_sweep.py`, `scripts/analyse_validation.py`
**Examples:** [`parameter_sweeps.smk:148`](../workflow/chapters/parameter_sweeps.smk), [`dynamics_validation.smk:158`](../workflow/chapters/dynamics_validation.smk)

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
        hydra_dependencies("conf/parameter_sweeps/analyse_parameter_sweep.yaml"),
        "conf/parameter_sweeps/table_sweep_comparison.yaml",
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
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
        f"{{sweep_group}}_sweep_comparison.csv",
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
        f"{{sweep_group}}_sweep_comparison.md",
        # One LaTeX file per style.  The style is expanded here rather than
        # left as a wildcard: the rule's wildcard is the group, and a second
        # wildcard in the output would have to be filled by the caller.
        [
            f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/"
            f"{{sweep_group}}_sweep_comparison_{style}.tex"
            for style in TABLE_STYLES
        ],

    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),

    params:
        # Everything the shell needs is a param, so the toy pipeline can reuse
        # this rule with ``use rule ... as ... with:`` instead of duplicating it.
        folder=lambda wildcards: (
            f"{PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group}/tables/sweep_comparison"
        ),
        table_config="conf/parameter_sweeps/table_sweep_comparison.yaml",
        sweep_csv=lambda wildcards: f"conf/parameter_sweeps/{wildcards.sweep_group}.csv",

    log:
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/tables/sweep_comparison/analyse.log",

    shell:
        """
        {PYTHON} scripts/analyse_parameter_sweep.py \
            hydra.run.dir={params.folder} \
            sweep_group={wildcards.sweep_group} \
            sweep_dir={PARAMETER_SWEEP_FOLDER}/{wildcards.sweep_group} \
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
- **An analysis script that draws figures names them from `output_names`.** `analyse_validation.py` calls `fig.savefig()` directly rather than going through `BasePlot.publish`, so it has no `output_file` to override. The rule passes a `+output_names={family:...,error_vs_time_family:...}` mapping instead, and the script falls back to its built-in names when the key is absent.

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
- **A reused figure rule must override `params.output_file` as well as `output`.** The inherited shell passes `+output_file={params.output_file}`, so leaving the param alone would write the real chapter's file name into the toy run directory. Override both, and keep the toy name distinct ([§4.6.5](#465-naming-the-output-from-the-rule)).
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
labels:
  # One entry per comparison result, in the order the rule passes them:
  # every variant except the base, which is the reference.
  - "Point-mass terrestrial planets - base"
```

- **The header comment block is part of the pattern.** It names the script, states that the file is a root config, gives the `--config-name` the rule uses, and explains the kernel dependency.
- **`defaults: /figures/_simulation`** brings in `/kernels`, `/figures/_base` (logging, seed, run dir) and the artifact defaults. A figure that composes an *experiment* config instead must **not** also compose `_simulation` — Hydra rejects the duplicate `/logging`.
- **No `output_file`.** The rule names the PDF ([§4.6.5](#465-naming-the-output-from-the-rule)); a config that set one would give the key two owners.
- **`labels`** is positional. Its length and order are dictated by the archetype ([§4.6](#46-simulation-figure)). When a variant is commented out of `VARIANTS`, its label must be commented out here too — and the comment should say so:

```yaml
labels:
  - "Base"
  - "Point-mass moons"
  # - "Ring approximation"
  - "Wang et al. (2023)"
```

- **`suptitle`** uses `{body1}`, `{body2}`, `{central_body}` placeholders filled by the plotter. Do not hard-code body names.

### 5.5 `conf/<stage>/table_<table>.yaml`

A table config names a **row source**, a **row system**, a list of **columns** and a **writer**:

```yaml
source: "parameters"
output_file: "parameter_change"

# The source is already one row per parameter, so each frame row is one table row.
group_by: null

columns:
  - name: "parameter"
  - name: "initial"
  - name: "final"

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

- **`source`** names a row source from `ROW_SOURCES` in [`sources.py`](../src/orbitdet/analysis/tables/sources.py). It loads the artifacts and returns the frame the table is built from. A new artifact shape is a new source function; a new table over an existing shape is a new config file.
- **`group_by`** is the row system: the column(s) one table row is computed from. `null` means each frame row is one table row, which is what a pre-aggregated source (one row per parameter, per fit, per paper) uses. A grouped source gets the raw analysis frame and its columns aggregate it.
- **`columns`** is a list of mappings, each with a `name` and a `type` from `COLUMN_TYPES` in [`columns.py`](../src/orbitdet/analysis/tables/columns.py). `type` defaults to `FrameColumn`, which carries a frame column through unchanged. The remaining keys go to the column class, so a config sets `unit`, `column`, `lags` and so on without the loader knowing them. `columns: null` shows every column of the frame, which is what a source whose columns depend on the data needs.
- **`total: true`** appends a total row computed over the pooled groups. Each column decides its own total cell; the default is blank. The run config's `total` overrides it, so a rule can pass `total=false` to drop the row without editing the table config.
- **`sort_by`** and **`filter`** act on the built rows, before the total. `filter` is a pandas query, e.g. `"n_rejected > 0"`.
- **`hidden_columns`** names columns to compute but not show, so a variant that groups by a column another variant displays does not repeat it.
- **`writer.styles` must match `TABLE_STYLES`** in [`_common.smk`](../workflow/chapters/_common.smk), because the rule declares one output per style.
- **`labels:`** maps a slug to a display name for a comparison table. The slug is the Hydra override key, so it cannot contain spaces.
- **`parameter_names` is not set here** when the names depend on which parameters a fit estimated — the rule passes them as an override.
- **`formats: parameter: "math"`** wraps a bare name such as `v_x` in `$...$`. A name that already carries its own delimiters — `"$\\alpha_0$"`, which is what a figure config needs for matplotlib mathtext — is passed through unchanged, so the same `parameter_names` list can serve both a figure and a table. Never wrap it twice: `$$...$$` is display math and breaks the table cell.

#### Shared fragments

A table config may compose shared fragments through a `defaults` list, the way a Hydra config does. `_load_with_defaults` in [`config.py`](../src/orbitdet/analysis/tables/config.py) walks the list, loads each entry from the same directory, and merges the file's own keys last so they win:

```yaml
defaults:
  - _observation_nights
  - ../tables/_source_labels
  - _self_

output_file: "observation_nights"
group_by: "source_set_id"
```

A fragment starts with `_`. Two variants of one table share a `_<table>` fragment and differ only in `output_file`, `group_by` and the caption, so they cannot drift apart. The label fragments `_source_labels` and `_observatory_labels` are composed the same way, and the figures compose them too.

The list is resolved against the config file's own directory, so a stage-local config names a shared fragment by its relative path, `../tables/_source_labels`. A base only one stage uses lives beside the configs that compose it, `conf/<stage>/_<base>.yaml`.

#### Column defaults

A column class carries a default `header`, `format` and `alignment`, so a table that shows a column the way its class intends does not repeat them. The writer block overrides them per column:

```yaml
columns:
  - name: "n_observations"
    type: "Count"
  - name: "rms"
    type: "ResidualRMS"
    unit: "arcsec"

writer:
  headers:
    n_observations: "$N$"
  formats:
    rms: ".3f"
```

#### Where a table config lives

A table config lives in the stage that writes it, `conf/<stage>/table_<table>.yaml`, together with a root config for the table script, `conf/<stage>/write_<table>.yaml`. `conf/tables/` holds only the fragments several stages compose — the label fragments `_source_labels` and `_observatory_labels`, which the figures compose too.

```yaml
# @package _global_

defaults:
  - /logging: default
  - _self_

seed: 42

table_config: "conf/<stage>/table_<table>.yaml"
output_name: null
estimation_output: "results/<stage>/estimation/estimation_output.tudat"

hydra:
  run:
    dir: results/${hydra.job.name}/${now:%Y-%m-%d_%H-%M-%S}
  job:
    chdir: false
```

The rule then selects it the way every other rule selects its config, and the table config stays a bare input because it is named by a plain key:

```python
input:
    "conf/<stage>/table_<table>.yaml",
    script=python_dependencies("scripts/write_estimation_table.py"),
    config=hydra_dependencies("conf/<stage>/write_<table>.yaml"),
    estimation_output=f"{ESTIMATION_FOLDER}/estimation_output.tudat",

params:
    config_name="<stage>/write_<table>",
    table_config="conf/<stage>/table_<table>.yaml",

shell:
    """
    {PYTHON} scripts/write_estimation_table.py \
        --config-name {params.config_name} \
        hydra.run.dir={params.folder} \
        table_config={params.table_config} \
        ...
    """
```

Editing that table then cannot invalidate another chapter's table, and the chapter's configs stay in one folder. The rule writes into its own run directory, `<STAGE>_FOLDER>/tables/<table>`, so `initialize()` cannot overwrite another table's provenance.

#### Source options

Everything outside `source`, `output_file`, `group_by`, `total`, `sort_by`, `filter`, `hidden_columns`, `columns` and `writer` is passed to the row source as a keyword argument, so a table config can set source options without the script knowing them. The `parameters` source takes, besides `parameter_names`:

- **`angle_parameters`** — the indices of the parameters that are angles. The estimator stores them in radians.
- **`angle_unit`** — `"rad"` (default) or `"deg"`. The a priori, final, change and formal-error columns are converted; the dimensionless ratios are not.

```yaml
angle_parameters:
  - 6
  - 7
  - 8
  - 9
angle_unit: "deg"
```

A converted table should say so in the caption or in `writer.notes`, which the writers emit as a table note.

---

## 6. Checklist for a new chapter

**Files**

- [ ] `workflow/chapters/<stage>.smk` — docstring, imports, `<STAGE>_FOLDER`, constants, rules, `all_<stage>`
- [ ] `conf/<stage>/README.md` — thesis section number and question
- [ ] `conf/<stage>/prop_base.yaml` — `# @package _global_`, `defaults` ending in `_self_`, `dependent_variables`
- [ ] `conf/<stage>/prop_<variant>.yaml` — one per non-base variant, `override` only what differs
- [ ] `conf/<stage>/fig_<figure>.yaml` — one per figure rule, with the header comment block and no `output_file`
- [ ] `conf/<stage>/table_<table>.yaml` + `conf/<stage>/write_<table>.yaml` — one pair per table rule the chapter writes

**Wiring**

- [ ] `rules.all_<stage>.input` added to `rule all` in [`workflow/Snakefile`](../workflow/Snakefile)
- [ ] Launch target added to [`.vscode/launch.json`](../.vscode/launch.json) (copy the `Snakemake: <stage> (all)` block)
- [ ] Any new dynamics model added to `conf/dynamics/` and, if it needs a different kernel set, to `KERNELS_FOR_DYNAMICS` in [`initial_state_estimation.smk`](../workflow/chapters/initial_state_estimation.smk)

**Consistency**

- [ ] `VARIANTS[0]` is the baseline
- [ ] Every `labels` list has the count its archetype requires, in `VARIANTS` order
- [ ] Commented-out variants are commented out in **both** `VARIANTS` and the matching `labels`
- [ ] No two rules share a `hydra.run.dir`
- [ ] Every figure output is `<stage>_<figure>[_<wildcard>].pdf` under a `figures/<figure>/` folder, so the flat upload has no collisions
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

4. **Undeclared `.fig` outputs.** Every plotter writes a `.fig` pickle alongside the PDF (`BasePlot.publish`). `chapter_5.smk`, `final_ephemeris.smk`, `prefit_residuals.smk`, `gaia_prefit_residuals.smk`, `gaia_residual_systematics.smk` and the three `weighting_sensitivity_*.smk` chapters declare it; `interior_moon_influence.smk`, `terrestrial_planet_influence.smk`, `pole_comparison.smk`, `initial_state_estimation.smk`, `parameter_sweeps.smk`, `toy_parameter_sweep.smk`, `gm_sweep.smk` and `dynamics_validation.smk` declare only the `.pdf`, so their pickle is invisible to Snakemake and can be stale. Declare both.

5. **`chapter_5.smk` predates the format.** It has no module docstring, uses `STAGE` instead of `<STAGE>_FOLDER`, has no rule docstrings, and its `all_chapter_5` uses `rules.<rule>.output` instead of listing paths. It is the one chapter that should be rewritten to match this document.

6. **`_common.smk` is not a chapter.** It declares no rules and exists only to define constants before the chapters that use them. Do not add rules to it.
