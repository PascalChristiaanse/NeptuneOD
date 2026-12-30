---
name: add-table
description: 'Use when adding, changing, or debugging a table in this Snakemake pipeline: a new `write_` rule, a `table_*.yaml` config, a column class, or a table that must run standalone with Hydra and as a Snakemake rule. Triggers on "add a table", "add a column", "write a table", "table config", "latex table", "tabulate", "table_", "write_ rule".'
---

# Add a table

A table **presents numbers**: derived quantities, ratios, statistics. It never
decides anything.

If the output is a verdict, a ranking, or a pass/fail, it is an analysis — use the
`add-analysis` skill. An analysis may publish a table; a table never publishes a
verdict.

A table is a **row source**, a **row system** (`group_by`), a list of **columns**
and a **writer**. All four are config; only a genuinely new kind of cell needs
code.

`docs/WORKFLOW_RULE_FORMAT.md` §4.10 and §5.5 are the authority. This skill is the
procedure.

## Ask first

Stop and ask when any of these is unclear. Guessing produces a table that is
wrong in a way nobody notices until the thesis is written.

- **Which table** the numbers belong to. A statistic that fits an existing table
  should be a column there, not a new table.
- **What one row is.** The row system decides every column's meaning. "One row
  per source" and "one row per source and observatory" are different tables.
- **Whether a column is new or a variant.** A different header or unit is a
  writer override; a different computation is a new column class.
- **Whether the source exists.** A new artifact shape is a new row source, which
  is a design decision.

## 1. Adding a column to an existing table

The common case. No new rule, no new config file.

1. **Reuse a column class if one fits.** `COLUMN_TYPES` in
   `src/orbitdet/analysis/tables/columns.py` lists them. `Count`, `Ratio`,
   `Mean`, `ResidualRMS`, `SigmaStat`, `DistinctCount`, `DistinctJoin`,
   `FrameColumn`, `SourceLabel`, `ComponentLabel`, `Chi2`, `ReducedChi2`,
   `LjungBox`, `NightCount`, `IndependentCount`.
2. **Add the entry** to the table config's `columns` list, in the position the
   column should appear. A column that derives from an earlier one — a ratio of
   two counts, a reduced chi-squared — must come after it.
3. **Override the presentation only if the class default is wrong.** The class
   carries a default `header`, `format` and `alignment`; the writer block
   overrides them per column.
4. **Check the total row.** A column whose total is not blank overrides
   `total()`; a count or a ratio usually does, a label usually does not.

```yaml
columns:
  - name: "n_observations"
    type: "Count"
  - name: "n_nights"
    type: "NightCount"
    gap_hours: 8.0
  - name: "observations_per_night"
    type: "Ratio"
    numerator: "n_observations"
    denominator: "n_nights"
```

## 2. Adding a new table

1. **Check the row source exists.** `ROW_SOURCES` in
   `src/orbitdet/analysis/tables/sources.py` maps the config's `source` key to a
   function that loads the artifacts and returns a `Frame`. If the artifact shape
   is new, write a source function — see §4.
2. **Decide whether a base is needed.** A base is a `_<base>.yaml` fragment
   holding everything several tables share: source, `group_by`, columns, formats,
   writer. A specialization composes it and sets only what differs.
   - **One table only** — no base. Write the config whole.
   - **Two or more tables differing in one or two keys** — write a base, then one
     specialization per table.
   - **A base shared across stages** — `conf/tables/_<base>.yaml`.
   - **A base only one stage uses** — `conf/<stage>/_<base>.yaml`.

   A base is frozen once written: every table composing it is invalidated when it
   changes, because the rule declares it as an input. Never add a key to a base to
   accommodate one table, and never change a base's columns or formats to suit a
   new table. If a base genuinely lacks something every table composing it needs,
   stop and ask — the answer is usually a new base.
3. **Write the config** at `conf/<stage>/table_<table>.yaml`, and the rule's
   private root config beside it at `conf/<stage>/write_<table>.yaml`:

```yaml
defaults:
  - _<base>
  - ../tables/_source_labels
  - _self_

source: "<row source>"
output_file: "<table>"

# The row system: the column(s) one table row is computed from.  ``null`` means
# each frame row is one table row, which is what a pre-aggregated source uses.
group_by: "<column>"

total: true
sort_by: "<column>"

columns:
  - name: "<column>"
    type: "<ColumnClass>"

writer:
  styles:
    - "booktabs"
    - "aa"
  caption: "..."
  label: "tab:<table>"
```

   - `source` is required and names a `ROW_SOURCES` entry.
   - `group_by` is the row system. `null` for a pre-aggregated source.
   - `columns: null` shows every column of the frame, which is what a source
     whose columns depend on the data needs.
   - `total`, `sort_by`, `filter` and `hidden_columns` are optional.
   - `total: true` adds a total row. The run config's `total` overrides it, so a
     rule can pass `total=false` to drop the row without editing the table
     config.
   - `writer.styles` must match `TABLE_STYLES` in `_common.smk`.
   - Everything outside those keys is passed to the row source as a keyword
     argument.
   - `output_file` is the standalone default. The rule overrides it with
     `output_name`, so the rule owns the name.
   - The root config names the table config by a plain key and carries the
     artifact defaults, so the script runs standalone with
     `--config-name <stage>/write_<table>`.
4. **Write the rule** in `workflow/chapters/<stage>.smk`, after the rule that
   produces the artifact it reads:

```python
rule write_<table>:
    """One sentence saying what the table reports."""

    input:
        python_dependencies("scripts/write_estimation_table.py"),
        hydra_dependencies("conf/<stage>/write_<table>.yaml"),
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
        config_name="<stage>/write_<table>",
        folder=f"{<STAGE>_FOLDER}/tables/<table>",
        table_config="conf/<stage>/table_<table>.yaml",
        output_name="<table>",

    log:
        f"{<STAGE>_FOLDER}/tables/<table>/<table>.log",

    shell:
        """
        {PYTHON} scripts/write_estimation_table.py \
            --config-name {params.config_name} \
            hydra.run.dir={params.folder} \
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
   - **Declare every output.** The script always writes `.csv` and `.md`, plus
     one `.tex` per style. An undeclared file is invisible to Snakemake and can
     go stale.
   - **One `.tex` per style.** Two styles write `<table>_booktabs.tex` and
     `<table>_aa.tex`; one style writes `<table>.tex` with no suffix. The output
     list must match `writer.styles`.
   - **Declare the base as a bare path.** `hydra_dependencies()` does not follow
     the table loader's `defaults` list.
   - **Always pass `output_name`.** The rule owns the name; the config's
     `output_file` is only the standalone default.
   - **The artifact path is an override**, not a literal. The config supplies the
     standalone default; the rule names the file.
   - Every value the shell needs is a `params:` entry, never an f-string.
   - A wildcard needs `wildcard_constraints`, and the wildcard goes in the file
     name as well as the folder.
5. **Wire it up.** Add every output to `all_<stage>`. A table repeated per
   variant uses `expand()` over the variant list, not one rule per variant.

## 3. Designing a new column

A column is one class in `src/orbitdet/analysis/tables/columns.py`, registered in
`COLUMN_TYPES` under the name a config uses.

```python
class MedianSigma(Column):
    """The median of a sigma column, in a reporting unit."""

    def __init__(self, name: str, column: str, unit: str | None = None, **kwargs):
        super().__init__(name, **kwargs)
        self.column = column
        self.unit = unit

    def compute(self, group: Group) -> object:
        if self.column not in group.rows.columns:
            raise ValueError(
                f"MedianSigma '{self.name}': column '{self.column}' is not in the "
                f"frame. Available: {sorted(group.rows.columns)}."
            )
        return _median(group.rows[self.column].to_numpy("float64")) * _unit_factor(self.unit)

    def total(self, group: Group, totals: Mapping[str, object]) -> object:
        return self.compute(group)
```

The contract:

- **`compute(group)` returns one cell.** `group.rows` is the group's slice of the
  frame, `group.key` the grouping value, `group.values` the cells already
  computed for this row (so a column can derive from an earlier one), and
  `group.context` the artifacts the source loaded (`access`, `output`,
  `chi2_per_set`, `n_parameters`, ...).
- **`total(group, totals)` returns the total-row cell.** The default is blank.
  `group` is the pooled group, `totals` the total cells already computed. A
  statistic that cannot be pooled — a Ljung-Box score over several instruments —
  returns `float("nan")` rather than a misleading number.
- **Raise `ValueError` when the row system does not make sense.** A missing
  column, a value that varies within a group, a context artifact the source did
  not load. The message names the column, what is missing, and what to do about
  it. A column that silently publishes blanks is worse than one that fails.
- **Carry a default `header`, `format` and `alignment`** when the class has an
  obvious presentation. The writer block overrides them.
- **No side effects.** A column reads; it does not write files, mutate the frame,
  or log a warning where an exception belongs.
- **No config reading.** The config passes options to `__init__`; the column does
  not look anything up.
- **One class per kind of cell.** If two tables need the same statistic, they
  share the class. If a class grows a `mode` argument that changes what it
  computes, it is two classes.

## 4. Adding a row source

Only when the artifact shape is new. A source is one function in
`src/orbitdet/analysis/tables/sources.py`, registered in `ROW_SOURCES`.

```python
def my_source(cfg: DictConfig, table_cfg: DictConfig) -> Frame:
    """One row per <item>, from <artifact>."""
    output = _load_estimation_output(cfg)
    frame = analysis_frame(ObservationAccess.build(...), unit=None, normalized=True)
    return Frame(data=frame, context=TableContext(output=output))
```

- **Load the artifacts, return a `Frame`.** The frame is the rows; the
  `TableContext` carries whatever a column may need beyond them.
- **Read the config, not the table config's presentation keys.** `table_cfg` is
  for source options such as `select`, `to_unit` or `lags`.
- **A grouped source returns the raw analysis frame** and lets the columns
  aggregate it. A pre-aggregated source returns one row per item and its columns
  select from it.
- **Raise when the artifact cannot support the table.** A collection with no
  `rejected` flag cannot say what the fit's input set was; a diverged fit has no
  parameters to tabulate.

## 5. Validate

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

Then read the `.tex` and confirm the caption, the label and the column headers are
what the thesis needs.

## Never

- A persistent test. Use one to check the table if you need to, then delete it.
  Suggest which tests would be useful instead of writing them.
- A commit without explicit approval.
