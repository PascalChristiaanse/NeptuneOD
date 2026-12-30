"""Config plumbing shared by the table sources and the table script.

A table is described by its own config file, exactly as a figure is: the file
names the row source, the row system, the columns it shows and the writer that
typesets it.  The script that runs a table therefore only has to name the file,
and editing one table's caption cannot invalidate another.

The writer is declared as a nested block so a table can be re-typeset for a
different journal without touching the source.  The block describes the
*content* (caption, headers, formats) once, and ``styles`` names every journal
format to emit from it::

    source: "parameters"
    output_file: "parameter_change"
    group_by: null
    writer:
      styles: ["booktabs", "aa"]
      caption: "Initial and final parameter values."
      label: "tab:parameter_change"
      headers:
        relative_change_percent: "$\\Delta$ [\\%]"
      formats:
        initial: ".6e"
      style_options:
        aa:
          typesize: "\\scriptsize"

That writes ``parameter_change_booktabs.tex`` and ``parameter_change_aa.tex``
from one description, so the two journals cannot drift apart.  A single style
writes ``parameter_change.tex`` with no suffix.

Example
-------
::

    from orbitdet.analysis.tables.config import attach_table_config, build_writers

    cfg = attach_table_config(cfg, "tab_parameter_change")
    writers = build_writers(cfg.tables["tab_parameter_change"].writer)
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from orbitdet.analysis.tables.latex import AATableWriter, LatexTableWriter

logger = logging.getLogger(__name__)

__all__ = [
    "WRITER_STYLES",
    "DEFAULT_STYLE",
    "attach_table_config",
    "build_columns",
    "build_writers",
    "resolve_total",
]

#: LaTeX styles a table config can request with its ``writer.styles`` list.
#: ``booktabs`` is the plain journal-neutral table; ``aa`` is the A&A / AAS
#: ``deluxetable`` environment.
WRITER_STYLES: dict[str, type[LatexTableWriter]] = {
    "booktabs": LatexTableWriter,
    "aa": AATableWriter,
}

#: Style used when a writer block names none.
DEFAULT_STYLE = "booktabs"


def attach_table_config(cfg: DictConfig, table_name: str) -> DictConfig:
    """Merge the table's own config file into ``cfg.tables.<table_name>``.

    A table config may compose shared fragments through a ``defaults`` list, the
    way a Hydra config does::

        defaults:
          - _source_labels
          - _self_

    ``OmegaConf.load`` does not resolve ``defaults``, so the list is walked here:
    each entry is loaded from the same directory and merged in order, with the
    table's own keys last so they win.  A fragment is a plain YAML file, not a
    Hydra config group, so no ``@package`` directive is involved.

    Parameters
    ----------
    cfg : DictConfig
        The run configuration, carrying the path of the table config in
        ``cfg.table_config``.
    table_name : str
        Name the table config is stored under, normally the stem of its file.

    Returns
    -------
    DictConfig
        The same configuration, with ``cfg.tables`` replaced by the single
        table block.
    """
    path = Path(str(cfg.table_config))
    logger.info("Loading table config from %s", path)

    table_cfg = _load_with_defaults(path)
    OmegaConf.set_struct(cfg, False)
    cfg.tables = {table_name: table_cfg}
    OmegaConf.set_struct(cfg, True)

    return cfg


def _load_with_defaults(path: Path) -> DictConfig:
    """Load a table config, resolving its ``defaults`` list against its folder.

    Parameters
    ----------
    path : Path
        The table config file.

    Returns
    -------
    DictConfig
        The merged configuration: every fragment in ``defaults`` order, then the
        file's own keys.

    Raises
    ------
    FileNotFoundError
        If a fragment named by ``defaults`` does not exist next to the config.
    """
    raw = OmegaConf.load(path)
    defaults = raw.pop("defaults", None)
    if not defaults:
        return raw

    merged = OmegaConf.create({})
    for entry in defaults:
        name = str(entry)
        if name == "_self_":
            continue
        fragment_path = path.parent / f"{name}.yaml"
        if not fragment_path.is_file():
            raise FileNotFoundError(
                f"Table config '{path}' names the fragment '{name}', but "
                f"{fragment_path} does not exist."
            )
        merged = OmegaConf.merge(merged, OmegaConf.load(fragment_path))

    return OmegaConf.merge(merged, raw)


def resolve_total(cfg: DictConfig, table_cfg: DictConfig) -> bool:
    """Return whether the table gets a total row.

    The table config decides, because whether a total means anything is a
    property of the row system: a table of per-source statistics can pool its
    rows, a table of per-specification sweep results cannot.  A run-level
    ``total`` overrides it, so a rule can drop the row from a table that
    normally has one - or add it to one that normally has none - without
    editing the table config.

    Parameters
    ----------
    cfg : DictConfig
        The run configuration, whose ``total`` is the override.
    table_cfg : DictConfig
        The table's own configuration.

    Returns
    -------
    bool
        The override when the run config sets one, else the table config's
        ``total``, else ``False``.
    """
    override = cfg.get("total")
    if override is not None:
        return bool(override)
    return bool(table_cfg.get("total", False))


def build_writers(
    writer_cfg: DictConfig | None,
    columns: Sequence = (),
) -> dict[str, LatexTableWriter]:
    """Construct one LaTeX writer per style named by *writer_cfg*.

    The block's content keys (``caption``, ``label``, ``headers``, ``formats``,
    ``alignments``, ...) are shared by every style, so the formats cannot drift
    apart.  ``style_options`` adds or overrides keys for one style only, which is
    where a journal-specific option such as the A&A ``typesize`` belongs.

    A column carries its own default header, format and alignment, so a table
    that shows a column the way its class intends does not repeat them in the
    config.  The writer block overrides them per column, which is how a table
    that shows the same statistic under a different name - the observatory
    variant of the observation-night table calls its first column
    ``Observatory`` - says so once.

    Parameters
    ----------
    writer_cfg : DictConfig, optional
        The table config's ``writer`` block.  ``None`` means the table publishes
        no LaTeX, which is what a table with no writer block asks for.
    columns : Sequence[Column] | None, optional
        The table's columns, in output order.  Their defaults fill in whatever
        the writer block leaves unset.  ``None`` means the table shows every
        column of the frame, so there are no defaults to apply.

    Returns
    -------
    dict[str, LatexTableWriter]
        Style name to writer, in the order the config lists them.  Empty when no
        block was given.

    Raises
    ------
    ValueError
        If the block names a style that is not in :data:`WRITER_STYLES`.
    """
    if writer_cfg is None:
        return {}

    options = OmegaConf.to_container(writer_cfg, resolve=True) or {}
    styles = options.pop("styles", None) or [DEFAULT_STYLE]
    style_options = options.pop("style_options", None) or {}

    for key, attribute in (
        ("headers", "header"),
        ("formats", "format"),
        ("alignments", "alignment"),
    ):
        defaults = {
            column.name: getattr(column, attribute)
            for column in columns or ()
            if getattr(column, attribute) is not None
        }
        defaults.update(options.get(key) or {})
        if defaults:
            options[key] = defaults

    writers: dict[str, LatexTableWriter] = {}
    for style in styles:
        writer_class = WRITER_STYLES.get(style)
        if writer_class is None:
            raise ValueError(f"Unknown table style '{style}'. Available: {sorted(WRITER_STYLES)}.")
        per_style = dict(options)
        per_style.update(style_options.get(style) or {})
        writers[style] = writer_class(**per_style)
    return writers


def build_columns(columns_cfg, labels: Mapping[str, str] | None = None) -> list:
    """Construct the column objects a table config declares.

    Each entry is a mapping with a ``name`` and an optional ``type`` (default
    ``FrameColumn``).  The remaining keys are passed to the column class, so a
    config can set ``unit``, ``column``, ``lags`` and so on without the loader
    knowing them.

    ``labels`` is the table's display-name mapping, which the config composes
    from a shared fragment through ``defaults``.  A column class that takes a
    ``labels`` argument receives it, so a table that names its rows does not
    repeat the mapping in every column entry.

    Parameters
    ----------
    columns_cfg : Sequence[Mapping] | None
        The table config's ``columns`` list.  ``None`` means the table shows
        every column of the frame.
    labels : Mapping[str, str], optional
        Displayed names, keyed by the value the column shows.

    Returns
    -------
    list | None
        The column objects, in config order, or ``None`` when the config lists
        none.  ``None`` tells :class:`~orbitdet.analysis.tables.table.Table` to
        show every column of the frame, which is what a source whose columns
        depend on the data needs.

    Raises
    ------
    ValueError
        If a column names an unknown type.
    """
    from orbitdet.analysis.tables.columns import COLUMN_TYPES

    if columns_cfg is None:
        return None

    labels = dict(labels or {})
    columns = []
    for entry in columns_cfg:
        options = dict(entry)
        name = options.pop("name")
        type_name = options.pop("type", "FrameColumn")
        column_class = COLUMN_TYPES.get(type_name)
        if column_class is None:
            raise ValueError(
                f"Column '{name}': unknown type '{type_name}'. Available: {sorted(COLUMN_TYPES)}."
            )
        if labels and "labels" in inspect.signature(column_class).parameters:
            options.setdefault("labels", labels)
        columns.append(column_class(name=name, **options))
    return columns
