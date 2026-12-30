"""Pipeline stage: compare the fits of one parameter-combination sweep.

Reads the results folder of one sweep group (``gravity`` or ``pole``), one
sub-directory per specification, and writes the group's comparison table: one
row per specification, with the truth table, the convergence verdict and the
residual statistics.

The truth table comes from the sweep's CSV, the same file the rule enumerates
with.  A fit directory with no output is still listed, with ``converged`` false
and NaN statistics, so a missing fit is visible rather than absent.

Runnable standalone::

    python scripts/analyse_parameter_sweep.py \\
        sweep_group=gravity \\
        sweep_dir=results/parameter_sweeps/gravity \\
        sweep_csv=conf/parameter_sweeps/gravity.csv

or as a Snakemake rule, which passes the same overrides.

Artifacts written into the Hydra run directory:

``<group>_sweep_comparison.csv`` / ``.md``
    The comparison table, one row per specification.
``<group>_sweep_comparison_<style>.tex``
    The same table in each LaTeX style the table config names.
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


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="parameter_sweeps/analyse_parameter_sweep",
)
@enforce_initialization
def main(cfg: DictConfig):
    group_name = str(cfg.sweep_group)

    table_name = Path(str(cfg.table_config)).stem
    cfg = attach_table_config(cfg, table_name)
    table_cfg = cfg.tables[table_name]

    # ``initialize`` writes the run metadata and freezes the config, so it runs
    # after the table config has been merged in.
    initialize(cfg)

    frame = ROW_SOURCES["sweep"](cfg, table_cfg)
    columns = build_columns(table_cfg.get("columns"))
    table = Table(
        frame,
        columns=columns,
        group_by=table_cfg.get("group_by"),
        total=resolve_total(cfg, table_cfg),
        sort_by=table_cfg.get("sort_by"),
        filter=table_cfg.get("filter"),
    )
    result = table.build()

    # The total row is not a specification, so it does not count towards the
    # convergence tally.  ``build`` appends it last.
    n_specifications = len(result) - int(resolve_total(cfg, table_cfg))
    logger.info(
        "%d of %d specifications converged in the '%s' sweep.",
        int(result["converged"].iloc[:n_specifications].astype(bool).sum()),
        n_specifications,
        group_name,
    )

    output_name = cfg.get("output_name") or table_cfg.get("output_file", table_name)
    publish(
        result,
        name=Path(str(output_name)).stem,
        writers=build_writers(table_cfg.get("writer"), columns),
    )
    logger.info("Sweep comparison written to %s", HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()
