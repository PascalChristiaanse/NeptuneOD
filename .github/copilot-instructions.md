# NeptuneOD

A thesis pipeline: Snakemake stages, each running one Hydra script.

## Code

- Minimal, clean, professional. Less is more.
- No function unless it is reused. Do not atomize for its own sake.
- Comment only what the code cannot say. Docstrings feed the Sphinx autodoc, so
  keep them short and accurate.
- No READMEs or documentation files unless asked.

## Tests

**Do not add persistent tests.** A test file is not part of the deliverable.

- Use tests to check your own work while writing code. Delete them before you
  finish.
- Never add a test file, a test function, or a fixture to `test/`.
- Never extend an existing test to cover new code.
- When the work is done, **suggest which tests would be useful** and let the user
  decide. Do not write them.

The suite is already over 2000 tests. Adding more by default defeats its purpose.

## Every stage runs two ways

```bash
python scripts/<stage>.py                      # standalone, default config
python scripts/<stage>.py hydra.run.dir=...    # as a Snakemake rule
```

A rule passes every value the shell needs as a `params:` entry, never as an
f-string, so `use rule ... with:` can override it.

## Paths are configurable

Every input and output path is a config key, so a rule can name it on the command
line. Never hard-code a path in a rule's `shell:`.

- The script reads the path from the config; the rule overrides it.
- The output directory is `hydra.run.dir`.
- The output file name is a config key too, so the rule owns it and the config
  only supplies the standalone default.

A rule that hard-codes a path cannot be reused, and its output cannot be
redirected without editing the rule.

## Every Hydra run gets its own directory

`initialize()` writes `config.yaml`, `metadata.yaml`, `conda_environment.yaml` and
`run.log` into `hydra.run.dir`. Two rules sharing one directory overwrite each
other's provenance: the second run's config replaces the first's, and its log
replaces the first's.

So every rule that runs a Hydra script gets a directory no other rule writes to.
A rule that writes into a folder another rule already owns gets a subdirectory
named after itself.

## Naming

| Kind | Config | Rule |
|---|---|---|
| Figure | `conf/<stage>/fig_<figure>.yaml` | `plot_<figure>` |
| Table | `conf/<stage>/table_<table>.yaml` | `write_<table>` |
| Calculation | `conf/<stage>/calc_<name>.yaml` | `calc_<name>` |
| Collection | `conf/<stage>/coll_<name>.yaml` | `coll_<name>` |
| Estimation | `conf/<stage>/estimate_<name>.yaml` | `estimate_<name>` |
| Propagation | `conf/<stage>/propagate_<variant>.yaml` | `propagate_<variant>` |
| Subset | `conf/<stage>/subset_<name>.yaml` | `subset_<name>` |
| Generation | `conf/<stage>/generate_<name>.yaml` | `generate_<name>` |
| Analysis | `conf/<stage>/analyse_<name>.yaml` | `analyse_<name>` |
| Validation | `conf/<stage>/validate_<name>.yaml` | `validate_<name>` |
| Aggregate | — | `all_<stage>` |

- A script's default config is `conf/<script_stem>.yaml`.
- A shared fragment starts with `_`.
- Rename a file to match this table when you touch it. Do not rename unrelated
  files in the same change.

## Tables

A table config lives in the stage that writes it. There is no global table
directory.

- `conf/tables/_<base>.yaml` — a fully generalized base: producer, columns,
  formats, writer. No stage-specific values.
- `conf/<stage>/table_<table>.yaml` — a specialization. Composes the base through
  `defaults` and sets only what differs: `output_file`, the grouping key, the
  caption and label.

A base that only one stage uses belongs in that stage, not in `conf/tables/`.

## Snakemake

- `snakemake -n` before running. If the target does more than plotting, report
  the summary and stop.
- At most `--cores 8`.
- Never `--force` or `--forceall`.
- Never commit without explicit approval.
