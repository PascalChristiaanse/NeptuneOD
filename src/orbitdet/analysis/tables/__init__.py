"""The table layer: a frame, a list of columns, and a row system.

A table is described by a config file, not by a class.  The config names a *row
source* (which artifact to read and what one row is), a ``group_by`` (the row
system), a list of *columns* (one class per kind of cell) and a *writer* (how the
result is typeset).  Adding a table is a config file; adding a column is a column
class plus a config entry.

See :mod:`orbitdet.analysis.tables.table` for the model,
:mod:`orbitdet.analysis.tables.columns` for the column classes,
:mod:`orbitdet.analysis.tables.sources` for the row sources and
:mod:`orbitdet.analysis.tables.config` for the config plumbing.
"""

from .columns import COLUMN_TYPES, Column, source_label
from .config import (
    DEFAULT_STYLE,
    WRITER_STYLES,
    attach_table_config,
    build_columns,
    build_writers,
    resolve_total,
)
from .latex import AATableWriter, LatexTableWriter, escape_latex
from .publish import publish
from .sources import ROW_SOURCES
from .table import Frame, Group, Table, TableContext

__all__ = [
    "AATableWriter",
    "COLUMN_TYPES",
    "Column",
    "DEFAULT_STYLE",
    "Frame",
    "Group",
    "LatexTableWriter",
    "ROW_SOURCES",
    "Table",
    "TableContext",
    "WRITER_STYLES",
    "attach_table_config",
    "build_columns",
    "build_writers",
    "escape_latex",
    "publish",
    "resolve_total",
    "source_label",
]
