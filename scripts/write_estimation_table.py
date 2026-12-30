"""Pipeline stage: write one table from a saved artifact.

This is the table counterpart of ``scripts/plot_estimation_figure.py``.  It
loads the artifacts a table config names, builds the rows through the row source
the config declares, computes the columns the config lists, and publishes the
result as CSV, Markdown and one LaTeX file per style.

Runnable standalone::

    python scripts/write_estimation_table.py \\
        table_config=conf/initial_state_estimation/table_parameter_change.yaml \\
        estimation_output=results/initial_state_estimation/IAU2015/jacobson2009/estimation_output.tudat

or as a Snakemake rule, which passes the same overrides.

Table selection
---------------
A table config names its row source with a ``source`` key (e.g.
``source: "postfit_residuals"``), the row system with ``group_by``, and the
columns it shows as a list of mappings.  The script stays free of per-table
knowledge: adding a table is a config file, and adding a column is a column
class plus a config entry.
"""

import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from orbitdet.analysis.tables.config import (
    attach_table_config,
    build_columns,
    build_writers,
    resolve_total,
)
from orbitdet.analysis.tables.publish import publish
from orbitdet.analysis.tables.sources import ROW_SOURCES
from orbitdet.analysis.tables.table import Table
from orbitdet.reproducibility import enforce_initialization, initialize

logger = logging.getLogger(__name__)


def _output_stem(cfg: DictConfig, table_cfg: DictConfig, table_name: str) -> str:
    """Return the stem the table's files are written under.

    ``output_name`` on the run config wins, so a rule that writes the same table
    once per model can keep the files apart.  Otherwise the table config's
    ``output_file`` names the output, and the config's own stem is the fallback.
    """
    override = cfg.get("output_name")
    if override:
        return Path(str(override)).stem
    return Path(str(table_cfg.get("output_file", table_name))).stem


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="write_estimation_table",
)
@enforce_initialization
def main(cfg: DictConfig):
    table_name = Path(cfg.table_config).stem

    cfg = attach_table_config(cfg, table_name)
    table_cfg = cfg.tables[table_name]

    # ``initialize`` writes the run metadata and freezes the config, so it runs
    # after the table config has been merged in.
    initialize(cfg)

    source_name = table_cfg.get("source")
    if source_name is None:
        raise ValueError(
            f"Table config '{cfg.table_config}' has no 'source' key. "
            f"Available: {sorted(ROW_SOURCES)}."
        )
    source = ROW_SOURCES.get(source_name)
    if source is None:
        raise ValueError(f"Unknown table source '{source_name}'. Available: {sorted(ROW_SOURCES)}.")

    logger.info("Building table '%s' from source '%s'...", table_name, source_name)
    frame = source(cfg, table_cfg)

    # The two display-name blocks are disjoint - a key is either an MPC
    # observatory code or a ``source_set_id`` - so a column can be handed both
    # and look its own key up.  That is what lets the per-source and
    # per-observatory variants of a table share one column list.
    labels = {
        **(table_cfg.get("source_labels") or {}),
        **(table_cfg.get("observatory_labels") or {}),
    }
    columns = build_columns(table_cfg.get("columns"), labels=labels)
    # A variant that groups by the column another variant shows does not need it
    # twice: the row label already carries the value.  Hiding it keeps the two
    # variants on one column list, so they cannot drift apart.  ``columns`` is
    # ``None`` when the config shows every frame column, and then there is no
    # list to hide from.
    for column in columns or ():
        if column.name in (table_cfg.get("hidden_columns") or ()):
            column.hidden = True
    table = Table(
        frame,
        columns=columns,
        group_by=table_cfg.get("group_by"),
        total=resolve_total(cfg, table_cfg),
        sort_by=table_cfg.get("sort_by"),
        filter=table_cfg.get("filter"),
    )
    result = table.build()

    logger.info("Writing table '%s'...", table_name)
    publish(
        result,
        name=_output_stem(cfg, table_cfg, table_name),
        writers=build_writers(table_cfg.get("writer"), columns),
    )
    logger.info("Table '%s' written to %s", table_name, HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()
