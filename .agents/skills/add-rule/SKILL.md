---
name: add-rule
description: 'Use when adding, changing, or debugging a producing rule in this Snakemake pipeline: a `generate_`, `subset_`, `propagate_`, `calc_` or `estimate_` rule, the stage config it runs, or a `Paramspace` sweep over a truth-table CSV. Triggers on "add a rule", "add a stage step", "propagate X", "fit X", "generate observations", "subset the collection", "parameter sweep", "truth table", "Paramspace", "estimate_ rule", "propagate_ rule".'
---

# Add a producing rule

A producing rule does the expensive work and writes an artifact. It draws no
figures and writes no tables — those are separate rules, so a change to a title
never re-runs a fit.

For a figure, table or analysis, use `add-figure`, `add-table` or `add-analysis`.

`docs/WORKFLOW_RULE_FORMAT.md` §4.1–4.5 are the authority. This skill is the
procedure.

## 1. Pick the kind

| Kind | Script | Config | Rule |
|---|---|---|---|
| Collection | `generate_observation_collection.py` | `coll_<name>.yaml` | `generate_<name>` |
| Subset | `subset_observation_collection.py` | `subset_<name>.yaml` | `subset_<name>` |
| Propagation | `propagate_trajectory.py` | `propagate_<variant>.yaml` | `propagate_<variant>` |
| Covariance | `propagate_covariance.py` | `calc_<name>.yaml` | `calc_<name>` |
| Estimation | `solve_estimation.py` | `estimate_<name>.yaml` | `estimate_<name>` |
| Residuals | `prefit_residuals.py` | `calc_<name>.yaml` | `calc_<name>` |
| Outlier rejection | `apply_outlier_rejection.py` | `calc_<name>.yaml` | `calc_<name>` |
| Ledger | `write_correction_ledger.py` | `calc_<name>.yaml` | `calc_<name>` |

`calc_` is the catch-all for a stage that computes something from an existing
artifact. If the work needs a new script, stop and ask. A new stage script is a
design decision.

## 2. Config

`conf/<stage>/<prefix>_<name>.yaml`. A Hydra root config.

```yaml
# @package _global_

defaults:
  - /dynamics: <model>
  - /kernels: <set>
  - /logging: default
  - _self_

seed: 42

# Every path is a key, so the rule overrides it.
observations: "results/<stage>/<default>"

hydra:
  run:
    dir: results/${hydra.job.name}/${now:%Y-%m-%d_%H-%M-%S}
  job:
    chdir: false
```

A variant config composes a base and overrides only what differs:

```yaml
# @package _global_

defaults:
  - propagate_base
  - _self_

override:
  bodies_to_create.Neptune.terrestrial_planets: true
```

## 3. Rule

In `workflow/chapters/<stage>.smk`, after the rules that produce its inputs.

```python
rule <prefix>_<name>:
    """One sentence saying what the rule produces."""

    input:
        python_dependencies("scripts/<script>.py"),
        hydra_dependencies("conf/<stage>/<prefix>_<name>.yaml"),
        <artifact>=f"{<STAGE>_FOLDER}/<path>",

    output:
        f"{<STAGE>_FOLDER}/<name>/<artifact>",

    params:
        config_name="<stage>/<prefix>_<name>",
        folder=f"{<STAGE>_FOLDER}/<name>",

    log:
        f"{<STAGE>_FOLDER}/<name>/<prefix>_<name>.log",

    shell:
        """
        {PYTHON} scripts/<script>.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
            <artifact>={input.<artifact>} \
            > {log} 2>&1
        """
```

Non-negotiables:

- **The rule gets its own run directory.** `initialize()` overwrites
  `config.yaml` and `run.log`.
- **Every path is a config key**, overridden on the command line. Never a literal
  in the shell.
- **Every value the shell needs is a `params:` entry**, never an f-string.
- **Declare every artifact the stage writes**, including logs the analysis reads.
- A wildcard needs `wildcard_constraints`.

## 4. A stage that can legitimately produce nothing

A fit whose parameters are not separately observable diverges: the normal matrix
is singular and no artifacts are written. That is a property of the parameter
set, not a pipeline failure.

Wrap the artifacts in `touch()` and let the stage record the divergence:

```python
output:
    touch(f"{<STAGE>_FOLDER}/<name>/estimation_output.tudat"),
    f"{<STAGE>_FOLDER}/<name>/estimation_log.log",
```

`touch()` creates an empty placeholder so the DAG stays alive. Consumers check
for `estimation_diverged.json` before loading, so a placeholder is never mistaken
for a fit.

Use it only where the stage can legitimately produce nothing. A propagation that
fails is a failure, not a divergence. A variant you do not want is commented out
of the variant list, not `touch()`ed.

## 5. A log the analysis reads is an output

`estimation_log.log` is declared as an output, not a `log:`, because the analysis
reads it to judge convergence. The estimator reports that only in its own log.

If a downstream rule reads a file, it is an output. If only a human reads it, it
is a `log:`.

## 6. Choose the enumeration

Three kinds. Pick by what the cases are, not by what is convenient.

| Kind | Use when | Mechanism |
|---|---|---|
| **Named variants** | a handful of cases, each with a readable name | list + wildcard |
| **Variant with overrides** | the cases differ by one or two config keys | list + override, one config |
| **Combinations** | every combination of on/off parameters | `Paramspace` over a truth-table CSV |

Decision order:

1. Are the cases **combinations of toggles**? → `Paramspace` (§7).
2. Do the cases differ by **one or two keys**? → one config, variant as override.
3. Otherwise → one config per variant.

### Named variants

A list is the enumeration, and the wildcard is the name:

```python
VARIANTS = ["prop_base", "prop_point_mass_terrestrial"]

wildcard_constraints:
    variant="|".join(VARIANTS),
```

### One config per variant

The variant *is* the config file. Use it when the variants genuinely need
different files:

```python
input:
    lambda wildcards: hydra_dependencies(
        f"conf/<stage>/{wildcards.variant}.yaml"
    ),
output:
    f"{<STAGE>_FOLDER}/{{variant}}/propagation_result.tudat",
wildcard_constraints:
    variant="|".join(VARIANTS),
```

### One config for all variants

The variant is an override. Use it when the variants differ by one or two keys,
so one config cannot drift from another:

```python
input:
    hydra_dependencies("conf/<stage>/prefit_propagation.yaml"),
output:
    f"{<STAGE>_FOLDER}/{{pole_model}}/propagation_result.tudat",
wildcard_constraints:
    pole_model="|".join(POLE_MODELS),
```

A mapping from variant to the value it overrides keeps the shell free of
conditionals:

```python
KERNELS_FOR_DYNAMICS = {
    "jacobson2009": "jacobson2009",
    "jacobson2009_point_mass_moons": "nep098",
    "Wang2023": "jacobson2009",
}
```

## 7. Truth-table sweeps with `Paramspace`

When the variants are every combination of several on/off parameters, do not
write one config per combination. Write a **CSV truth table** — one row per fit,
one column per parameter, `True` meaning that fit estimates it — and let
`Paramspace` collapse each row into a single wildcard.

```csv
neptune_GM,triton_GM,neptune_j2_j4
False,False,False
False,False,True
True,True,True
```

```python
from snakemake.utils import Paramspace

SWEEP_PARAMSPACES = {
    group: Paramspace(
        slugify_columns(pd.read_csv(f"conf/parameter_sweeps/{group}.csv")),
        filename_params="*",
        single_wildcard="sweep_spec",
        param_sep="-",
    )
    for group in SWEEP_GROUPS
}
```

Each row becomes one wildcard value:

```
muN-False_muT-False_j2j4-False
muN-False_muT-False_j2j4-True
muN-True_muT-True_j2j4-True
```

The rule then looks exactly like any other wildcard rule:

```python
rule estimate_parameter_sweep:
    input:
        python_dependencies("scripts/solve_estimation.py"),
        lambda wildcards: hydra_dependencies(
            f"conf/{SWEEP_ESTIMATION_CONFIGS[wildcards.sweep_group]}.yaml"
        ),
    output:
        touch(f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_output.tudat"),
        f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_log.log",
    wildcard_constraints:
        sweep_group="|".join(SWEEP_GROUPS),
        sweep_spec=r"[A-Za-z0-9_-]+",
    params:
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
    shell:
        """
        {PYTHON} scripts/solve_estimation.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder}/{wildcards.sweep_group}/{wildcards.sweep_spec} \
            '{params.override}' \
            > {log} 2>&1
        """
```

### The four settings that matter

| Setting | Why |
|---|---|
| `single_wildcard="sweep_spec"` | Collapses the whole row into one wildcard instead of one per column |
| `filename_params="*"` | Every column goes into the name, so the folder is unique per row |
| `param_sep="-"` | Paramspace defaults to `~`, which Hydra's override grammar rejects |
| `slugify_columns(...)` | Shortens the columns before the name is built |

### Why the columns are slugified

The CSV columns are the Hydra config keys under
`estimation.parameters_to_estimate`, so they stay descriptive. Only the *file
name* is abbreviated, because the pole group's all-false row is 160 characters
before the rule prefix and `.pdf` suffix are added — over the 150-character limit
of the flat figure upload.

`orbitdet.sweep_slugs.PARAMETER_SLUGS` is the whole vocabulary. A column with no
entry raises rather than silently producing a long path. `parameter_keys()`
translates a wildcard back to config keys, so the Hydra override is unchanged.

### The wildcard is constrained by a regex, not a list

The list lives in the CSV, so `sweep_spec=r"[A-Za-z0-9_-]+"` is the constraint.
The enumeration comes from `SWEEP_PARAMSPACES[group].instance_patterns` in the
`all_` rule:

```python
expand(
    f"{PARAMETER_SWEEP_FOLDER}/{{sweep_group}}/{{sweep_spec}}/estimation_output.tudat",
    sweep_group=SWEEP_GROUPS,
    sweep_spec=lambda wildcards: list(
        SWEEP_PARAMSPACES[wildcards.sweep_group].instance_patterns
    ),
)
```

`instance_patterns` is a generator, so wrap it in `list()`.

### One config per group

A shared config would make every edit re-run both groups, because the config is a
declared input. Give each group its own.

### When not to use it

`Paramspace` earns its place when the variants are every combination of several
on/off parameters: the truth table is then data rather than code, and the analysis
can read it back.

Do not use it for a single config. A one-row CSV is a file to maintain for no
return.

A sweep whose columns are independent values rather than toggles is a judgement
call. `dynamics_validation` keeps `Paramspace` for its four columns
(`dynamics_model`, `integrator_type`, `timestep`, `strategy`) because the CSV is
the sweep's definition and the analysis reads it back. The wildcards are long, but
the table is the source of truth.

### The one failure mode

Two rows can produce the same pattern if a value contains the next column's name
and separator:

```python
frame = pd.DataFrame({"a": ["x_b-y", "x"], "b": ["z", "y_b-z"]})
# patterns: ['a-x_b-y_b-z', 'a-x_b-y_b-z']   <- identical
```

`instance()` then parses both back to the first row, so two fits share a folder
and one silently overwrites the other. Keep values free of the column names and
of `_`.

## 8. Wire it up

Add every output to `all_<stage>`. A rule repeated per variant uses `expand()`
over the variant list.

## 9. Validate

```bash
snakemake --snakefile workflow/Snakefile -n all_<stage> --cores 4
```

Check the job count: one per variant, or one per rule. Too few means the rule is
unreachable; too many means a wildcard over-matches.

**Do not run it.** A producing rule propagates, fits or collects, which is
expensive. Report the dry-run summary and stop.

To confirm the shell works, run one job by hand against an existing artifact:

```bash
python scripts/<script>.py \
    --config-name <stage>/<prefix>_<name> \
    hydra.run.dir=/tmp/check \
    <artifact>=results/<stage>/<existing>
```

## Never

- A persistent test. Use one to check the rule if you need to, then delete it.
  Suggest which tests would be useful instead of writing them.
- `--force` or `--forceall`.
- A commit without explicit approval.
