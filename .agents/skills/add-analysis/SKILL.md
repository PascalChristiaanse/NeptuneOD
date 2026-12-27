---
name: add-analysis
description: 'Use when adding, changing, or debugging an analysis stage in this Snakemake pipeline: a new `analyse_` rule, an `analyse_*.yaml` config, or a script that reduces many artifacts into a verdict, a gate, or a summary table. Triggers on "add an analysis", "analyse X", "compare all fits", "convergence verdict", "tolerance gate", "analyse_ rule".'
---

# Add an analysis

An analysis **makes a judgement**: a convergence verdict, a ranking, a tolerance
gate. It is the only rule kind that may fail the stage.

A figure that overlays several results is **not** an analysis. It has a plotter
class, publishes through `BasePlot`, and cannot fail the stage. Use the
`add-figure` skill for it.

A table that presents numbers is **not** an analysis either. Use the `add-table`
skill. The test is whether the output decides something:

- A number, a ratio, a statistic → table.
- A verdict, a ranking, "is this good enough", a pass/fail → analysis.

An analysis may publish a table. A table never publishes a verdict.

`docs/WORKFLOW_RULE_FORMAT.md` §4.11 is the authority. This skill is the procedure.

## 1. Decide what the judgement is

- **A verdict** — converged or not, better or worse, which specification wins.
- **A gate** — does this meet a tolerance? The stage fails when it does not.
- **A ranking** — which of these is best, and by how much.

If there is no judgement, it is a table or a figure, not an analysis.

## 2. Config

`conf/<stage>/analyse_<name>.yaml`. A Hydra root config.

```yaml
# @package _global_

defaults:
  - /logging: default
  - _self_

seed: 42

# What to analyse, and where its artifacts live.
<group>: "<default>"
<artifacts_dir>: "results/<stage>/<default>"

# The criterion the judgement uses. Omit to disable the gate.
tolerance: null

hydra:
  run:
    dir: results/${hydra.job.name}/${now:%Y-%m-%d_%H-%M-%S}
  job:
    chdir: false
```

Every path is a key, so the rule overrides it. The criterion is a key too, so a
stage can tighten it without editing the script.

## 3. Script

`scripts/analyse_<name>.py`. Same skeleton as every other stage:

```python
@hydra.main(version_base=None, config_path="../conf", config_name="<stage>/analyse_<name>")
@enforce_initialization
def main(cfg: DictConfig):
    initialize(cfg)
    ...
```

- Read every artifact the config names.
- Compute the judgement.
- Publish the evidence — a table through `TableView`, a JSON verdict, or both.
- **Gate last.** Write the verdict before raising, so the reason survives the
  failure and can be inspected afterwards.

A missing artifact is reported, not skipped silently: a fit that produced no
output is listed as not converged, so it is visible rather than absent.

## 4. Rule

In `workflow/chapters/<stage>.smk`, after the rules that produce its inputs.

```python
rule analyse_<name>:
    """One sentence saying what the analysis decides."""

    input:
        python_dependencies("scripts/analyse_<name>.py"),
        hydra_dependencies("conf/<stage>/analyse_<name>.yaml"),
        <artifacts>=expand(
            f"{<STAGE>_FOLDER}/{{<wildcard>}}/<artifact>",
            <wildcard>=<LIST>,
        ),

    output:
        f"{<STAGE>_FOLDER}/<name>/<name>.csv",
        f"{<STAGE>_FOLDER}/<name>/<name>.md",
        f"{<STAGE>_FOLDER}/<name>/<name>_booktabs.tex",
        f"{<STAGE>_FOLDER}/<name>/<name>_aa.tex",
        f"{<STAGE>_FOLDER}/<name>/<name>_summary.json",

    wildcard_constraints:
        <wildcard>="|".join(<LIST>),

    params:
        config_name="<stage>/analyse_<name>",
        output_name="<name>",

    log:
        f"{<STAGE>_FOLDER}/<name>/analyse.log",

    shell:
        """
        {PYTHON} scripts/analyse_<name>.py \
            --config-name {params.config_name} \
            hydra.run.dir={<STAGE>_FOLDER}/<name> \
            <artifacts_dir>={<STAGE>_FOLDER} \
            output_name={params.output_name} \
            > {log} 2>&1
        """
```

Non-negotiables:

- **The analysis gets its own run directory.** `initialize()` overwrites
  `config.yaml` and `run.log`.
- **Declare every output**, including the JSON verdict and every table file.
- **The gate belongs here, not in the producing rule.** The producing rule must
  be able to run every case; only the analysis knows what "good enough" means.
- **A figure drawn by an analysis script names itself from `output_names`.**
  Such a script calls `fig.savefig()` directly, so it has no `output_file` to
  override. Pass `+output_names={key:name,...}` as a string, because Hydra cannot
  take a nested mapping on the command line.
- Every value the shell needs is a `params:` entry, never an f-string.

## 5. Wire it up

Add every output to `all_<stage>`. An analysis repeated per group uses `expand()`.

A figure that consumes the analysis's table declares that table as its input, so
the DAG orders them. The specification curve reads the sweep comparison CSV this
way.

## 6. Validate

```bash
snakemake --snakefile workflow/Snakefile -n all_<stage> --cores 4
```

An analysis is cheap, so run it:

```bash
snakemake --snakefile workflow/Snakefile all_<stage> --cores 8
```

If the dry run shows the target would also propagate, fit or collect, do not run
it. Report the dry-run summary and stop.

If the analysis gates, confirm the failure is the intended one: the summary JSON
must exist and name the failing cases.

## Never

- A persistent test. Use one to check the analysis if you need to, then delete
  it. Suggest which tests would be useful instead of writing them.
- A commit without explicit approval.
