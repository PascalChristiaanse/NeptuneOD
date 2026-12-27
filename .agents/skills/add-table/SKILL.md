---
name: add-table
description: 'Use when adding, changing, or debugging a table in this Snakemake pipeline: a new `write_` rule, a `table_*.yaml` config, a table producer class, or a table that must run standalone with Hydra and as a Snakemake rule. Triggers on "add a table", "write a table", "table config", "latex table", "tabulate", "table_", "write_ rule".'
---

# Add a table

A table **presents numbers**: derived quantities, ratios, statistics. It never
decides anything.

If the output is a verdict, a ranking, or a pass/fail, it is an analysis — use the
`add-analysis` skill. An analysis may publish a table; a table never publishes a
verdict.

A table is a producer class, a table config, and a Snakemake rule. The rule and
config are always new; the producer usually exists.

`docs/WORKFLOW_RULE_FORMAT.md` §4.10 and §5.5 are the authority. This skill is the
procedure.

## 1. Check the producer exists

Look in `TABLE_BUILDERS` in `scripts/write_estimation_table.py`. If the class is
missing, stop and ask how the table should be built. A new producer is a design
decision.

## 2. Decide whether a base is needed

A base is a `_<base>.yaml` fragment holding everything several tables share:
producer, columns, formats, writer. A specialization composes it and sets only
what differs.

- **One table only** — no base. Write the config whole.
- **Two or more tables differing in one or two keys** — write a base, then one
  specialization per table.
- **A base shared across stages** — `conf/tables/_<base>.yaml`.
- **A base only one stage uses** — `conf/<stage>/_<base>.yaml`.

### A base is frozen once written

Every table that composes a base is invalidated when the base changes, because
the rule declares the base as an input. That is correct, and it is almost never
what you want.

- Never add a key to a base to accommodate one table. Put it in that table's
  specialization.
- Never change a base's columns, formats or writer to suit a new table. If the
  new table needs different ones, it needs its own base.
- If a base genuinely lacks something every table composing it needs, stop and
  ask. The answer is usually a new base, not an edit to the existing one.

## 3. Config

`conf/<stage>/table_<table>.yaml`. A specialization composes its base through
`defaults`:

```yaml
# @package _global_

defaults:
  - _<base>
  - _self_

table: "<ProducerClass>"
output_file: "<table>"

writer:
  caption: "..."
  label: "tab:<table>"
```

A config with no base sets the producer, the columns and the writer itself.

- `table` names the producer class. It is required.
- `columns` selects from the columns the producer derives. Omit it to show all.
- `writer.styles` names every LaTeX format to emit. `TABLE_STYLES` in
  `_common.smk` lists the ones the pipeline uses.
- Everything outside `table`, `output_file`, `writer` and `columns` is passed to
  the producer as a keyword argument.
- `output_file` is the standalone default. The rule overrides it with
  `output_name`, so the rule owns the name.

## 4. Rule

In `workflow/chapters/<stage>.smk`, after the rule that produces the artifact it
reads.

```python
rule write_<table>:
    """One sentence saying what the table reports."""

    input:
        python_dependencies("scripts/write_estimation_table.py"),
        hydra_dependencies("conf/write_estimation_table.yaml"),
        # The table config is named by a plain key, and its ``defaults`` list is
        # resolved by the table loader rather than by Hydra, so neither file is
        # visible to hydra_dependencies().
        "conf/<stage>/table_<table>.yaml",
        "conf/tables/_<base>.yaml",
        <artifact>=f"{<STAGE>_FOLDER}/<path>",

    output:
        f"{<STAGE>_FOLDER}/tables/<table>/<table>.csv",
        f"{<STAGE>_FOLDER}/tables/<table>/<table>.md",
        f"{<STAGE>_FOLDER}/tables/<table>/<table>_booktabs.tex",
        f"{<STAGE>_FOLDER}/tables/<table>/<table>_aa.tex",

    params:
        table_config="conf/<stage>/table_<table>.yaml",
        output_name="<table>",

    log:
        f"{<STAGE>_FOLDER}/tables/<table>/<table>.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            hydra.run.dir={<STAGE>_FOLDER}/tables/<table> \
            table_config={params.table_config} \
            <artifact>={input.<artifact>} \
            output_name={params.output_name} \
            > {log} 2>&1
        """
```

Non-negotiables:

- **The table gets its own run directory.** `hydra.run.dir` is
  `<STAGE>_FOLDER>/tables/<table>`, never a folder another rule writes to.
  `initialize()` overwrites `config.yaml` and `run.log`, so a shared directory
  destroys the other rule's provenance.
- **Declare every output.** The script always writes `.csv` and `.md`, plus one
  `.tex` per style. An undeclared file is invisible to Snakemake and can go
  stale.
- **One `.tex` per style.** Two styles write `<table>_booktabs.tex` and
  `<table>_aa.tex`; one style writes `<table>.tex` with no suffix. The output
  list must match `writer.styles`.
- **Declare the base as a bare path.** `hydra_dependencies()` does not follow the
  table loader's `defaults` list.
- **Always pass `output_name`.** The rule owns the name; the config's
  `output_file` is only the standalone default. Without it the name has two
  owners and the rule's `output:` path can drift from the config.
- **The artifact path is an override**, not a literal. The config supplies the
  standalone default; the rule names the file.
- Every value the shell needs is a `params:` entry, never an f-string.
- A wildcard needs `wildcard_constraints`, and the wildcard goes in the file name
  as well as the folder.

## 5. Wire it up

Add every output to `all_<stage>`. A table repeated per variant uses `expand()`
over the variant list, not one rule per variant.

## 6. Validate

```bash
snakemake --snakefile workflow/Snakefile -n all_<stage> --cores 4
```

Check the job count: one new job per table, or one per variant. Too few means the
rule is unreachable; too many means a wildcard over-matches.

A table is cheap, so run it:

```bash
snakemake --snakefile workflow/Snakefile all_<stage> --cores 8
```

If the dry run shows the target would also propagate, fit or collect, do not run
it. Report the dry-run summary and stop.

Then read the `.tex` and confirm the caption, the label and the column headers
are what the thesis needs.

## Never

- A persistent test. Use one to check the table if you need to, then delete it.
  Suggest which tests would be useful instead of writing them.
- A commit without explicit approval.
