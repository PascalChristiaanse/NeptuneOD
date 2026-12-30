"""Publish a built table as CSV, Markdown and one LaTeX file per style."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from hydra.core.hydra_config import HydraConfig

from orbitdet.analysis.tables.latex import LatexTableWriter

logger = logging.getLogger(__name__)

__all__ = ["publish"]


def publish(
    frame: pd.DataFrame,
    name: str,
    writers: Mapping[str, LatexTableWriter] | None = None,
) -> pd.DataFrame:
    """Write *frame* to the Hydra run directory.

    A single writer style writes ``<name>.tex``; several write
    ``<name>_<style>.tex``, so the files cannot overwrite each other.

    Parameters
    ----------
    frame : pd.DataFrame
        The table to publish.
    name : str
        Base name for the output files.
    writers : Mapping[str, LatexTableWriter], optional
        LaTeX renderers keyed by style name.  Empty publishes only CSV and
        Markdown.

    Returns
    -------
    pd.DataFrame
        The published frame.
    """
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame.to_csv(output_dir / f"{name}.csv", index=False)
    (output_dir / f"{name}.md").write_text(_to_markdown(frame))

    writers = dict(writers or {})
    for style, writer in writers.items():
        stem = name if len(writers) == 1 else f"{name}_{style}"
        (output_dir / f"{stem}.tex").write_text(writer.render(frame))

    return frame


def _to_markdown(frame: pd.DataFrame) -> str:
    """Render a dataframe as a GitHub-flavoured markdown table."""
    try:
        return frame.to_markdown(index=False)
    except ImportError:
        columns = [str(c) for c in frame.columns]
        lines = ["| " + " | ".join(columns) + " |"]
        lines.append("| " + " | ".join("---" for _ in columns) + " |")
        for _, row in frame.iterrows():
            lines.append("| " + " | ".join(str(value) for value in row) + " |")
        return "\n".join(lines) + "\n"
