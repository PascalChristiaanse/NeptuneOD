"""The bibliography of an observation collection, one row per cited paper.

A collection config names the datasets it is built from, and each dataset config
carries the bibliography its descriptor published.  This table collects those
entries, so a chapter can cite exactly the papers its figures rest on rather than
the whole NSDB catalogue.

The entries come from :class:`~orbitdet.data.nsdb_parser.ReferenceEntry`, which
the NSDB reader parses out of the descriptor's free-text bibliography.  A dataset
that cites several papers contributes several rows; a dataset that cites none -
a simulated source, or a descriptor whose bibliography is prose - contributes
none.

The rows are ordered by year and then by author, which is the order a reference
list is read in, and de-duplicated: several datasets routinely cite the same
paper, and a bibliography that repeated it once per dataset would be wrong.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["build_bibliography_frame", "COLUMNS"]

#: Columns the table derives, in output order.  The DOI and arXiv identifier are
#: not among them: NSDB states one of each across the whole catalogue, so a
#: column of dashes would cost more than it tells.
COLUMNS: tuple[str, ...] = (
    "year",
    "authors",
    "title",
    "journal",
    "volume",
    "pages",
    "bibcode",
    "cite",
    "datasets",
)


def _cite(bibcode: str | None) -> str | None:
    """Return the LaTeX citation command for a paper, or ``None``.

    The bibcode is the key the bibliography file uses, so the cell is a
    ``\\textcite`` the document resolves itself: the table never repeats an
    author-year label that the bibliography already holds, and a corrected entry
    in the ``.bib`` file flows through without the table being regenerated.

    ``\\textcite`` rather than ``\\cite`` because the cell reads as part of a
    sentence - ``Jacobson (1991)`` - which is what a table column wants.
    """
    if not bibcode:
        return None
    return f"\\textcite{{{bibcode}}}"


def _entry_key(entry: Mapping) -> tuple:
    """Return the identity a bibliography entry is de-duplicated on.

    The bibcode is the canonical identifier when the entry carries one.  Without
    it, the APA citation is the best available: it is the label the entry is
    cited by, and two entries that share it are the same paper unless the source
    published twice in one year.
    """
    bibcode = entry.get("bibcode")
    if bibcode:
        return ("bibcode", str(bibcode))
    apa = entry.get("apa_citation")
    if apa:
        return ("apa_citation", str(apa))
    return ("authors", str(entry.get("authors") or ""), entry.get("year"))


def _is_citation(entry: Mapping) -> bool:
    """Return whether an entry names a paper rather than describing the data.

    A descriptor's bibliography sometimes holds a provenance note instead of a
    citation - ``The data were taken from Gaia Archive.``, ``Communicated to NSDC
    by W. M. Owen Jr.`` - which the parser records faithfully but which has no
    author, year or journal to list.  A row of blanks in a reference list is
    noise, so such an entry is dropped.
    """
    return any(entry.get(field) for field in ("authors", "year", "journal", "bibcode"))


def build_bibliography_frame(datasets: Mapping) -> pd.DataFrame:
    """Collect the papers a collection's datasets cite, one row per paper.

    Parameters
    ----------
    datasets : Mapping
        The composed collection config's ``datasets`` mapping, keyed by dataset
        name.  Each entry is a dataset config, which may carry ``references``
        (the parsed bibliography) and ``reference`` (the raw text).

    Returns
    -------
    pd.DataFrame
        One row per distinct cited paper, ordered by year and author, with the
        columns listed in :data:`COLUMNS`.

    Notes
    -----
    A dataset config that carries only ``reference`` and no ``references`` is
    reported as a warning rather than silently dropped: it means the descriptor
    was generated before the bibliography was parsed, and the table would be
    missing a paper the chapter cites.
    """
    rows: dict[tuple, dict] = {}

    for dataset_name, dataset_cfg in datasets.items():
        entries: Sequence[Mapping] = dataset_cfg.get("references") or ()
        if not entries and dataset_cfg.get("reference"):
            logger.warning(
                "Dataset '%s' carries a reference but no parsed bibliography; "
                "regenerate its config to include it in the table.",
                dataset_name,
            )
        for entry in entries:
            if not _is_citation(entry):
                continue
            key = _entry_key(entry)
            row = rows.get(key)
            if row is None:
                row = rows[key] = {
                    "year": entry.get("year"),
                    "authors": entry.get("authors"),
                    "title": entry.get("title"),
                    "journal": entry.get("journal"),
                    "volume": entry.get("volume"),
                    "pages": entry.get("pages"),
                    "bibcode": entry.get("bibcode"),
                    "cite": _cite(entry.get("bibcode")),
                    "datasets": [],
                }
            row["datasets"].append(str(dataset_name))

    frame = pd.DataFrame(list(rows.values()), columns=list(COLUMNS))
    if frame.empty:
        return frame

    frame["year"] = frame["year"].astype("Int64")
    frame["datasets"] = frame["datasets"].map(lambda names: ", ".join(sorted(names)))
    # A missing year sorts last rather than first, so an entry that states none
    # does not head the list.
    return frame.sort_values(
        ["year", "authors"],
        na_position="last",
        ignore_index=True,
    )
