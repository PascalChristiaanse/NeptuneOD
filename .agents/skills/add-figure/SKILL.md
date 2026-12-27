---
name: add-figure
description: 'Use when adding, changing, or debugging a figure in this Snakemake pipeline: a new plot rule, a `fig_*.yaml` config, a plotter class, or a figure that must run standalone with Hydra and as a Snakemake rule. Triggers on "add a figure", "plot X", "draw X", "new plot", "figure config", "plotter", "fig_", "plot_ rule", "show the figure".'
---

# Add a figure

A figure is a plotter class, a Hydra root config, and a Snakemake rule. The rule
and config are always new; the plotter usually exists.

`docs/WORKFLOW_RULE_FORMAT.md` §4.6–4.9 and §5.4 are the authority. This skill is
the procedure.

## 1. Pick the family

| Family | Script | Base config | Reads |
|---|---|---|---|
| Simulation | `scripts/plot_simulation_figure.py` | `/figures/_simulation` | `simulation_result` |
| Estimation | `scripts/plot_estimation_figure.py` | `/figures/_estimation` | `estimation_output` |
| Residual | `scripts/plot_residuals_figure.py` | `/figures/_residuals` | `observations` + `standard_frame` |
| Sweep | `scripts/plot_sweep_figure.py` | `/figures/_sweep` | `sweep_table` |

A figure that needs the system of bodies (RSW rotation, covariance ellipses)
composes the experiment config instead, and the rule repeats its `dynamics=` /
`kernels=` overrides. Never compose both: Hydra rejects the duplicate `/logging`.

A figure that overlays several results is still a figure: it has a plotter class
and publishes through `BasePlot`. If what you actually need is a verdict, a
tolerance gate, or a summary table, use the `add-analysis` skill instead.

## 2. Check the plotter exists

Look in the family script's `FIGURE_BUILDERS`. If the class is missing, stop and
ask how the figure should be drawn. A new plotter class is a design decision.

## 3. Config

`conf/<stage>/fig_<figure>.yaml`. A Hydra root config, so its keys arrive at the
top level.

```yaml
# @package _global_

defaults:
  - /figures/_<family>
  - _self_

plotter: "<ClassName>"
```

Add only the keys the plotter reads. No `output_file`: the rule owns the name.

The artifact path is a config key (`simulation_result`, `estimation_output`,
`observations`, `standard_frame`, `sweep_table`), so the rule overrides it on the
command line. Never hard-code it in the shell.

## 4. Rule

In `workflow/chapters/<stage>.smk`, after the rule that produces the artifact it
reads.

```python
rule plot_<figure>:
    """One sentence saying what the figure shows."""

    input:
        python_dependencies("scripts/plot_<family>_figure.py"),
        hydra_dependencies("conf/<stage>/fig_<figure>.yaml"),
        <artifact>=f"{<STAGE>_FOLDER}/<path>",

    output:
        f"{<STAGE>_FOLDER}/figures/<figure>/<stage>_<figure>.pdf",
        f"{<STAGE>_FOLDER}/figures/<figure>/<stage>_<figure>.fig",

    params:
        config_name="<stage>/fig_<figure>",
        output_file="<stage>_<figure>.pdf",

    log:
        f"{<STAGE>_FOLDER}/figures/<figure>/<figure>.log",

    shell:
        """
        {PYTHON} scripts/plot_<family>_figure.py \
            --config-name {params.config_name} \
            hydra.run.dir={<STAGE>_FOLDER}/figures/<figure> \
            <artifact>={input.<artifact>} \
            +output_file={params.output_file} \
            > {log} 2>&1
        """
```

Non-negotiables:

- `+output_file=` with the plus. The key is absent from the config, so a plain
  override fails.
- The file name is `<stage>_<figure>[_<wildcard>].pdf`. Figures upload as one flat
  folder; the stage prefix is the only thing preventing collisions.
- Declare the `.fig`. The plotter always writes it.
- The figure gets its own `figures/<figure>/` run directory. `initialize()`
  overwrites `config.yaml` and `run.log`, so two rules sharing one `hydra.run.dir`
  destroy each other's provenance.
- Every value the shell needs is a `params:` entry, never an f-string in the shell.
- The artifact path is an override (`<artifact>={input.<artifact>}`), not a
  literal. The config supplies the standalone default; the rule names the file.
- A wildcard needs `wildcard_constraints`, and the wildcard goes in the file name
  as well as the folder.

## 5. Wire it up

Add both outputs to `all_<stage>` in the same chapter. A figure repeated per
variant uses `expand()` over the variant list, not one rule per variant.

## 6. Validate

```bash
snakemake --snakefile workflow/Snakefile -n all_<stage> --cores 4
```

Check the job count: one new job per figure, or one per variant. Too few means the
rule is unreachable; too many means a wildcard over-matches.

If the dry run shows the target does nothing but plotting, run it:

```bash
snakemake --snakefile workflow/Snakefile all_<stage> --cores 8
```

If it would also propagate, fit or collect, do not run it. Report the dry-run
summary and stop.

Then preview the figure. Open the canvas with the `.fig` path:

```
open_canvas canvasId="neptuneod-figure" instanceId="fig-<figure>" input={"path": "<STAGE>_FOLDER>/figures/<figure>/<stage>_<figure>.fig"}
```

The canvas is disposable: it opens matplotlib's own interactive page, so pan,
zoom-to-rectangle, home, back, forward and download all work. Closing it stops
the server. Use `invoke_canvas_action` with `reload` after re-running the rule.
Report the `.pdf` and `.fig` paths.

## Never

- `--force` or `--forceall`.
- More than `--cores 8`.
- A persistent test. Use one to check the figure if you need to, then delete it.
  Suggest which tests would be useful instead of writing them.
- A commit without explicit approval. When the figure is done, suggest the
  commits, fixes separate from new figures.
