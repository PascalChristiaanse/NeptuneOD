"""Parsing of NSDB dataset descriptor pages into :class:`NSDBRecord` objects.

NSDB (the IMCCE Natural Satellite Data Base) publishes each dataset as a pair of
files: a ``.html`` descriptor and a ``.txt`` data file. This module reads the
descriptor only. It is pure: no network access, no Tudat, no dataframe — just
HTML text in, a record out.

Descriptor layout
-----------------
The descriptor's ``<pre>`` block is divided into sections introduced by a
heading line::

    Contents.        # what the dataset holds: planet, satellites, dates, ...
    [References.]    # bibliography (heading spelling varies, see below)
    Informations.    # the astrometric metadata: frame, equinox, time scale, ...
    [Comments.]      # free text
    Format.          # numbered description of the data columns

Each of ``Contents.`` and ``Informations.`` is a ``key: value`` block where a
long value continues on indented following lines.

Heading spellings in the wild
-----------------------------
Across the 83 datasets in ``data/raw`` the heading is *not* consistent, and a
parser that insists on one spelling silently loses sections:

===================  =====
Spelling             Count
===================  =====
``References.``      49
``Reference.``       26
``Reference``         5
``Informations.``    82
``Comments.``        68
none of the above     3
===================  =====

So headings are matched case-insensitively, with or without the trailing period,
by :meth:`NSDBParser.normalise_heading`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import bs4
import pyparsing as pp

logger = logging.getLogger(__name__)

__all__ = [
    "NSDBRecord",
    "NSDBParser",
    "ReferenceEntry",
    "ReferenceRange",
    "SECTION_ALIASES",
    "FORMAT_COLUMN_SEPARATOR",
    "apa_citation",
]


#: Section heading (lowercased, period stripped) to canonical section name.
#: Both the singular and plural reference headings occur in real data.
SECTION_ALIASES: dict[str, str] = {
    "contents": "contents",
    "informations": "informations",
    "information": "informations",
    "reference": "reference",
    "references": "reference",
    "comments": "comments",
    "comment": "comments",
    "format": "format",
}

#: A rule of four or more hyphens, marking the start of the worked data example
#: at the end of the Format section.
FORMAT_COLUMN_SEPARATOR = re.compile(r"^-{4,}\s*$")

#: ``N. description`` — the numbered column declaration itself.
_FORMAT_ENTRY = re.compile(r"^(\d+)\.\s*(.*)$")

#: ``083 - Golosseevo-Kiev``. The code is bounded to three digits, which is what
#: MPC codes are, so a stray bibliography line such as ``1874MNRAS__35___49D``
#: or ``1874 - P. 49`` cannot masquerade as an observatory.
_OBSERVATORY_ENTRY = re.compile(r"^(\d{1,3})\s*-\s*(.+)$")

#: ``999 Bordeaux-Floirac`` — code and name with no separator dash (nm0018).
_OBSERVATORY_ENTRY_NO_DASH = re.compile(r"^(\d{1,3})\s+([A-Za-z].*)$")

#: ``H80 - Halsted observatory`` — MPC also issues codes beginning with a
#: letter (nm0028).
_OBSERVATORY_ENTRY_ALPHANUMERIC = re.compile(r"^([A-Z]\d{2})\s*-\s*(.+)$")

#: ``Cambridge`` — a name with no code at all (nm0051).
_OBSERVATORY_ENTRY_NAME_ONLY = re.compile(r"^([A-Za-z][A-Za-z .,'()\-]*)$")

#: ``083 - DL: A telescope`` or ``1 - Reflector, D=156 cm``. Whitespace is
#: required on *both* sides of the dash. Without that requirement the pattern
#: also matches free-text descriptions such as ``26-inch refractor``,
#: ``40-inch`` and ``1-m reflectors``, eight of which occur in real data — each
#: would be split into a bogus entry with index 26, 40 or 1.
_TELESCOPE_ENTRY = re.compile(r"^(\d+)\s+-\s+(.+)$")

#: ``code 337`` embedded in a telescope description.
_EMBEDDED_CODE = re.compile(r"code\s+(\d+)", re.IGNORECASE)

_DATE_RANGE = re.compile(r"^(\d{4})\s*-\s*(\d{4})$")
_BARE_YEAR = re.compile(r"^(\d{4})$")
_PLANET_ENTRY = re.compile(r"^(\d+)\s*-\s*(.*)$")
_YEAR = re.compile(r"\d{4}")

#: ``1.`` or ``10.`` — the numbering NSDB puts in front of a bibliography entry
#: when a dataset cites several papers.
_REFERENCE_NUMBER = re.compile(r"^\d{1,2}\s*\.\s*")

#: ``(1996)`` — the publication year of a bibliography entry. Only a
#: parenthesised year is trusted as an entry boundary; a bare one also occurs in
#: volume and page numbers.
_REFERENCE_YEAR = re.compile(r"\((1[6-9]\d{2}|20\d{2})\)")

#: ``Icarus. 2020. Volume 343`` — a year standing alone between periods, which is
#: how the entries that omit the parenthesised form state theirs.
_REFERENCE_DOTTED_YEAR = re.compile(r"(?<!\d)\.\s*(1[6-9]\d{2}|20\d{2})\s*\.")

#: An ADS bibcode: ``1988AJ_____95_1562W``. Nineteen characters — a four-digit
#: year, a five-character journal, a five-character volume, a four-character
#: page and the initial. NSDB writes the volume and page fields with underscores
#: where ADS uses dots, and pads them to the same width, so the shape is
#: preserved even though the separator is not.
_BIBCODE = re.compile(r"^\d{4}[A-Za-z&._]{5}[A-Za-z0-9._]{5}[A-Za-z0-9._]{4}[A-Za-z._]$")

#: ``10.3847/1538-3881/abf121``.
_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)")

#: ``arXiv:2206.05561``.
_ARXIV = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})", re.IGNORECASE)

#: ``V. 120.``, ``vol. 22``, ``Volume 343`` — the volume of a journal article.
_REFERENCE_VOLUME = re.compile(r"\b(?:V|Vol|Volume)\.?\s*(\d+)", re.IGNORECASE)

#: ``P. 107-109.``, ``p. 49-61``, ``pp.339-341`` — the page range.
_REFERENCE_PAGES = re.compile(r"\bpp?\.?\s*([A-Z]?\d+\s*[-–]\s*[A-Z]?\d+)", re.IGNORECASE)

#: ``Observation from 1 to 114 - reference 1`` - the row range a descriptor
#: attributes to one of its papers.  Four spellings occur across the corpus::
#:
#:     Observation from   1 to  114 - reference 1
#:     Observations  1 - 16 : Reference 1
#:     Observations from  1 to  7 were taken from [1]
#:
#: The pattern is anchored on the ``Observation(s)`` word and the
#: ``reference``/``[N]`` tail rather than on the digits alone.  That is
#: load-bearing: ``nm0053``'s comment block runs on into prose - ``1836-1838
#: Moved home to "Starfield"`` - and a bare ``\d+-\d+`` would read the year 1838
#: as a row number.
_REFERENCE_RANGE = re.compile(
    r"observations?\s+(?:from\s+)?(\d+)\s*(?:to|-)\s*(\d+)"
    r"(?:\s*(?:were\s+taken\s+from|:|-)?\s*(?:reference|ref\.?|\[)\s*(\d+))",
    re.IGNORECASE,
)

#: ``key: value``. Keys are words, spaces and periods only. The exclusion of
#: ``-`` and ``:`` is deliberate and load-bearing: it is what stops a
#: continuation line such as ``188 - Z6: The 60-cm Zeiss Reflector`` from being
#: promoted to a key of its own.
_KEY = pp.Regex(r"[\w .]+")("key")
_VALUE = pp.Regex(r"[^\n]*")("value")
_FIELD = _KEY + pp.Suppress(pp.Literal(":")) + _VALUE

#: A ``key: value`` line, as a plain regex. Used where a malformed line must be
#: rejected rather than raise, which the pyparsing grammar does.
_KEY_LINE = re.compile(r"^[\w .]+\s*:")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def decode_descriptor(raw: bytes) -> str:
    """Decode a descriptor's bytes to text.

    NSDB is not consistent about encoding.  Most descriptors are UTF-8, but two
    (``nm0017``, ``nm0018``) are cp1252, and decoding those as UTF-8 with
    ``errors="replace"`` turns the en dash in ``(1997-2007)`` into a question
    mark.  Both of the non-UTF-8 descriptors decode cleanly as cp1252, so that
    is tried before falling back to replacement.

    A leading byte-order mark is dropped: five descriptors carry one, and left
    in place it would make the first heading line unrecognisable.

    Args:
        raw: The descriptor file's bytes.

    Returns:
        The decoded text.
    """
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return text.lstrip("\ufeff")


def _as_lines(value: str | list[str] | None) -> list[str]:
    """Return a field's value as a list of non-empty stripped lines."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _as_scalar(value: str | list[str] | None) -> str | None:
    """Collapse a possibly multi-line value into a single spaced string.

    The Informations fields are semantically single-valued even when NSDB wraps
    them across lines, so joining with a space and collapsing runs of whitespace
    reconstructs the intended value. ``telescope`` and ``observatory`` are the
    exceptions and are never passed through here.
    """
    lines = _as_lines(value)
    if not lines:
        return None
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def _resolve_telescope_code(
    name_to_code: dict[str, int | None],
    wanted: str,
) -> int | None:
    """Resolve a telescope name written in a Format column to its observatory code.

    A Format column names its instruments in whatever shorthand its author used,
    which is not always the full name in the ``telescope`` field it refers to.
    ``sm0074`` writes ``1 - DLFA`` where the field says ``083 - DLFA (Double Long
    Focus Astrograph), D/f=0.4/5.5m``, so an exact-name lookup finds nothing and
    the dataset is rejected.

    An exact match is tried first, so a dataset that resolves today keeps its
    mapping.  Only then is a *unique* prefix match accepted, and only at a word
    boundary so that an abbreviation cannot match a longer unrelated name.  An
    ambiguous abbreviation yields ``None`` rather than a guess: pointing the
    observations at the wrong observatory is a silent positional error, whereas
    ``None`` is reported and investigated.

    Args:
        name_to_code: Telescope full name to observatory code.
        wanted: The shorthand from the Format column.

    Returns:
        The observatory code, or ``None`` if it cannot be determined uniquely.
    """
    if wanted in name_to_code:
        return name_to_code[wanted]

    candidates = {
        code
        for name, code in name_to_code.items()
        if name.startswith(wanted) and (len(name) == len(wanted) or name[len(wanted)] in " (,")
    }
    if len(candidates) == 1:
        return candidates.pop()
    return None


def _first_int(text: str) -> int | None:
    """Return the first run of digits in *text* as an int, or ``None``."""
    match = re.search(r"\d+", text or "")
    return int(match.group()) if match else None


#: One initial: ``R.``, ``R.C.``, ``J.-E.``, ``H.Y.``, ``C.D``, or a bare ``W``.
#: An acronym such as ``USNO`` is deliberately not matched: it has no period and
#: more than one letter.
_INITIAL = re.compile(r"^(?:[A-Z]\.(?:[A-Z]\.?)*(?:-[A-Z]\.?)*|[A-Z])$")

#: Initials glued to the surname with no space: ``S.M.Chanturia``, ``H.Y.Zhang``.
_GLUED_INITIALS = re.compile(r"^((?:[A-Z]\.)+)(.+)$")

#: Name suffixes that follow the initials: ``Hall A. Jr``, ``Henry III``.
_NAME_SUFFIXES = frozenset({"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"})

#: ``and 25 co-authors`` - the tail of a long author list NSDB abbreviates.
_CO_AUTHORS = re.compile(r"\s+and\s+(\d+)\s+co-authors?\s*$", re.IGNORECASE)

#: ``and`` as an author separator, with or without a preceding comma.
_AND_SEPARATOR = re.compile(r",?\s+and\s+", re.IGNORECASE)


def _is_initials(token: str) -> bool:
    """Return whether a token is nothing but name initials.

    ``H. E`` and ``R.C.`` are initials; ``Owen`` and ``USNO`` are not.
    """
    parts = token.split()
    return bool(parts) and all(_INITIAL.match(part) for part in parts)


def _starts_new_author(token: str) -> bool:
    """Return whether a comma-separated token begins a new author.

    NSDB writes an author either as ``Surname Initials`` or as ``Surname,
    Given``, and separates authors with the same comma.  A token that carries
    initials - ``Vieira Martins R``, ``R.C.Qiao``, ``P. Tanga`` - is therefore a
    new author, while a bare given name - ``Asaph``, ``William Henry Maloney`` -
    continues the one before it.
    """
    if _is_initials(token) or token.lower() in _NAME_SUFFIXES:
        return False
    if _GLUED_INITIALS.match(token):
        return True
    return any(_is_initials(part) for part in token.split())


def _author_units(authors: str) -> tuple[list[str], int]:
    """Split an author string into one unit per author.

    ``;`` and ``and`` separate authors unambiguously, so each such group is one
    author.  A comma is ambiguous: NSDB uses it both between authors and inside
    a name, so ``Hall, A., Jr.; Burton, H. E.`` is two authors while ``Hall,
    Asaph, Jr`` is one.  Within a group a comma therefore only separates when
    what follows it starts a new name, which :func:`_starts_new_author` decides.

    Args:
        authors: The author string, as :attr:`ReferenceEntry.authors` holds it.

    Returns:
        The author units, and how many further authors a ``co-authors`` tail
        stands for (``0`` when the string states none).
    """
    text = re.sub(r"\s+", " ", authors).strip()

    extra = 0
    match = _CO_AUTHORS.search(text)
    if match:
        extra = int(match.group(1))
        text = text[: match.start()]

    units: list[str] = []
    for group in _AND_SEPARATOR.sub("; ", text).split(";"):
        tokens = [token.strip() for token in group.split(",") if token.strip()]
        if not tokens:
            continue
        unit = tokens[0]
        for token in tokens[1:]:
            if _starts_new_author(token):
                units.append(unit)
                unit = token
            else:
                unit = f"{unit}, {token}"
        units.append(unit)
    return units, extra


def _surname(unit: str) -> str:
    """Return the surname an author unit is cited by.

    The surname is what remains once the initials and the suffix are removed,
    wherever they sit: ``Barnard, E. E``, ``E. E. Barnard`` and ``Barnard E. E``
    all give ``Barnard``.  A unit whose initials are glued to the surname
    (``S.M.Chanturia``) is split first.

    Args:
        unit: One author, as :func:`_author_units` returns it.

    Returns:
        The surname, or ``""`` when the unit holds nothing but initials.
    """
    text = unit.strip()
    glued = _GLUED_INITIALS.match(text)
    if glued:
        text = glued.group(2)

    tokens = text.split()
    suffix = ""
    while tokens and tokens[-1].lower() in _NAME_SUFFIXES:
        suffix = tokens.pop()

    # ``Surname, Given``: the surname is everything before the first comma.
    if "," in " ".join(tokens):
        tokens = " ".join(tokens).split(",", 1)[0].split()
    else:
        while tokens and _is_initials(tokens[-1]):
            tokens.pop()
        while tokens and _is_initials(tokens[0]):
            tokens.pop(0)

    name = " ".join(tokens).strip().rstrip(",")
    if not name:
        return ""
    return f"{name} {suffix}".strip() if suffix else name


def apa_citation(authors: str | None, year: int | None) -> str | None:
    """Render an author list and year as an APA-style in-text citation.

    This is the label a reference list is cited by, and the one a table can group
    on: ``Jacobson (1991)``, ``Stone & Harris (2000)``, ``Walker et al. (1978)``.
    APA abbreviates a list of three or more authors to the first author and
    ``et al.``, which is what makes the label short enough to be a column value
    and stable enough to be a grouping key.

    The surname is recovered from the author string rather than from a name
    parser, because NSDB's separators are inconsistent (see
    :attr:`ReferenceEntry.authors`).  A string that is not a name list - NSDB
    writes ``Communicated to NSDC by W. M. Owen Jr`` and ``N/A`` where a paper
    states no author - is passed through unchanged rather than mangled.

    Args:
        authors: The author string, or ``None``.
        year: The publication year, or ``None`` when the entry states none.

    Returns:
        The citation, or ``None`` when there is no author to cite.
    """
    if not authors or not authors.strip():
        return None

    units, extra = _author_units(authors)
    surnames = [name for name in (_surname(unit) for unit in units) if name]
    if not surnames:
        return None

    count = len(surnames) + extra
    if count == 1:
        who = surnames[0]
    elif count == 2:
        who = f"{surnames[0]} & {surnames[1]}"
    else:
        who = f"{surnames[0]} et al."

    return f"{who} ({year})" if year else who


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceRange:
    """A run of observations a descriptor attributes to one of its papers.

    A dataset that cites several papers usually says which rows came from which,
    in its ``Comments`` section::

        Observation from   1 to  114 - reference 1
        Observation from 115 to  163 - reference 2

    The numbering is 1-based over the dataset's data file, in file order, and the
    reference index is 1-based over the descriptor's bibliography in the order
    :meth:`NSDBParser.parse_references` returns it.

    Attributes:
        first: First row the range covers, 1-based and inclusive.
        last: Last row the range covers, 1-based and inclusive.
        index: The cited paper's position in the bibliography, 1-based.
    """

    first: int
    last: int
    index: int

    def covers(self, row: int) -> bool:
        """Return whether a 1-based row number falls in this range."""
        return self.first <= row <= self.last


@dataclass(frozen=True)
class ReferenceEntry:
    """One publication cited by a descriptor's bibliography.

    NSDB writes its bibliography as free text, and the formatting varies from
    dataset to dataset: some entries are numbered, some are separated by a blank
    line, some carry an ADS bibcode on a line of its own and some do not.  The
    fields below are what can be recovered reliably from that text; anything the
    source does not state is ``None`` rather than a guess.

    Attributes:
        text: The entry exactly as it appears in the descriptor, one line per
            source line. This is the authority; the parsed fields are a
            convenience over it.
        authors: The author string, verbatim, with the numbering and the year
            removed. Not split into individual names, because the separators
            (``,``, ``;``, ``and``) are used inconsistently and a surname
            containing a comma would be split wrongly.
        year: Publication year, or ``None`` when the entry states none.
        title: The article title, when the entry has one on a line of its own.
        journal: The journal or series name, when stated.
        volume: Volume number, when stated.
        pages: Page range, when stated.
        bibcode: The ADS bibcode, when the entry carries one.
        doi: The DOI, when stated.
        arxiv: The arXiv identifier, when stated.
        citation: A short author-year label, e.g. ``"Veiga C.H. (1996)"``. This
            is what a table shows when no ``source_labels`` override exists.
        apa_citation: The same label in APA in-text form, e.g. ``"Veiga &
            Vieira Martins (1996)"`` or ``"Walker et al. (1978)"``. This is the
            grouping key: APA abbreviates a list of three or more authors to the
            first and ``et al.``, so the label is short and does not vary with
            how many authors the source happened to list.
    """

    text: str
    authors: str | None = None
    year: int | None = None
    title: str | None = None
    journal: str | None = None
    volume: str | None = None
    pages: str | None = None
    bibcode: str | None = None
    doi: str | None = None
    arxiv: str | None = None
    citation: str | None = None
    apa_citation: str | None = None

    def to_config(self) -> dict[str, Any]:
        """Render the entry as a mapping, omitting the fields it does not have.

        Returns:
            A mapping ready for ``yaml.safe_dump``.
        """
        return {
            key: value
            for key, value in (
                ("authors", self.authors),
                ("year", self.year),
                ("title", self.title),
                ("journal", self.journal),
                ("volume", self.volume),
                ("pages", self.pages),
                ("bibcode", self.bibcode),
                ("doi", self.doi),
                ("arxiv", self.arxiv),
                ("citation", self.citation),
                ("apa_citation", self.apa_citation),
                ("text", self.text),
            )
            if value is not None
        }


@dataclass(frozen=True)
class NSDBRecord:
    """Everything a descriptor page says about one NSDB dataset.

    Attributes:
        identifier: Dataset name, e.g. ``nm0001``.
        sections: Raw text of each section, keyed by canonical name.
        contents: The parsed ``key: value`` mapping of the Contents section.
        informations: The parsed ``key: value`` mapping of the Informations
            section.
        format_columns: Data column index (1-based) to description.
        planet: ``{"number": int, "name": str}``, or ``None``.
        satellites: Short name to ``{"designation", "number_of_observations"}``.
        total_number: Declared observation count, or ``None``.
        dates: ``{"start_year", "end_year"}``, or ``None``.
        observatories: ``[{"code", "name", "telescopes"}]`` in file order.
        telescopes: ``[{"code", "name", "description", "index"}]``, or a plain
            descriptive string for single-telescope datasets that do not use
            observatory-code prefixes, or ``None``.
        telescope_index: Data column value to observatory code, for the two
            multi-observatory datasets. Empty when not applicable.
        observables: The fused observation type, e.g.
            ``absolute_absolute_CCD_nsdb``. This is the key the observation
            factories are registered under, so it must not be renamed.
        parameters: The remaining Informations fields, already mapped to their
            snake_case config names.
        reference: Bibliography text, or ``None``.
        references: The bibliography split into individual publications. Empty
            when the descriptor cites nothing.
        reference_ranges: The row ranges the ``Comments`` section attributes to
            individual papers, 1-based over the data file. Empty when the
            descriptor states none, in which case every row carries the
            dataset-level citation.
        comments: Free-text comments, or ``None``.
        unparsed_observatory_lines: Observatory-section lines that did not match
            the ``NNN - Name`` form. Recorded rather than discarded so that a
            parsing gap is visible instead of silently dropping data.
    """

    identifier: str
    sections: dict[str, str] = field(default_factory=dict)
    contents: dict[str, Any] = field(default_factory=dict)
    informations: dict[str, Any] = field(default_factory=dict)
    format_columns: dict[int, str] = field(default_factory=dict)

    planet: dict[str, Any] | None = None
    satellites: dict[str, dict[str, Any]] = field(default_factory=dict)
    total_number: int | None = None
    dates: dict[str, int] | None = None
    observatories: list[dict[str, Any]] = field(default_factory=list)
    telescopes: list[dict[str, Any]] | str | None = None
    telescope_index: dict[str, int | None] = field(default_factory=dict)
    observables: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    reference: str | None = None
    references: list[ReferenceEntry] = field(default_factory=list)
    reference_ranges: list[ReferenceRange] = field(default_factory=list)
    comments: str | None = None
    unparsed_observatory_lines: list[str] = field(default_factory=list)

    @property
    def primary_observatory_code(self) -> int | str | None:
        """The first observatory's MPC code.

        This is the value the observation factories actually consume. It comes
        from the ``observatory:`` line itself, so it is the one entry that a
        continuation-absorbing parse of the section cannot corrupt.

        Returns:
            The code as it appears in the source: normally an ``int``, but a
            ``str`` for MPC's letter-prefixed codes such as ``H80``, and
            ``None`` for the few datasets that name an observatory without a
            code.
        """
        return self.observatories[0].get("code") if self.observatories else None

    def to_config(self, data_file: str | Path | None = None) -> dict[str, Any]:
        """Build the flat mapping written out as a dataset YAML config.

        The key order reproduces the previously generated configs, and
        ``type`` keeps its fused form, because the observation factories are
        registered under that exact string and the 82 existing configs in
        ``conf/datasets/generated`` were written with it.

        Args:
            data_file: Path to the dataset's ``.txt`` file. When given it is
                added under ``file`` as an absolute path, which is how the
                factories locate the data.

        Returns:
            An ordered mapping ready for ``yaml.safe_dump``.
        """
        config: dict[str, Any] = {
            "identifier": self.identifier,
            "format_columns": {
                str(index): self.format_columns[index] for index in sorted(self.format_columns)
            },
        }

        if self.planet is not None:
            config["planet"] = self.planet
        if self.satellites:
            config["satellites"] = self.satellites
        if self.total_number is not None:
            config["total_number"] = self.total_number
        if self.observables is not None:
            config["type"] = self.observables
        if self.dates is not None:
            config["dates"] = self.dates
        if self.observatories:
            config["observatory"] = self.observatories
        if "relative_to" in self.parameters:
            config["relative_to"] = self.parameters["relative_to"]

        # The Informations fields, in their established order.
        for key in (
            "reference_frame",
            "centre_of_frame",
            "epoch_of_equinox",
            "time_scale",
            "reduction",
            "coordinates",
            "diff_refraction",
            "receptor",
            "observers",
            "data_included_in_standard_data_file",
        ):
            if key in self.parameters:
                config[key] = self.parameters[key]

        if self.telescopes is not None:
            config["telescope"] = self.telescopes

        # Both spellings are emitted so a consumer may use either.
        if "centre_of_frame" in self.parameters:
            config["center_of_frame"] = self.parameters["centre_of_frame"]
        elif "center_of_frame" in self.parameters:
            config["center_of_frame"] = self.parameters["center_of_frame"]

        if self.telescope_index:
            config["telescope_index"] = self.telescope_index

        if self.reference is not None:
            config["reference"] = self.reference
        if self.references:
            config["references"] = [entry.to_config() for entry in self.references]
        if self.reference_ranges:
            config["reference_ranges"] = [
                {"first": span.first, "last": span.last, "index": span.index}
                for span in self.reference_ranges
            ]
        if self.comments is not None:
            config["comments"] = self.comments
        if data_file is not None:
            config["file"] = str(Path(data_file).resolve())

        return config


# ---------------------------------------------------------------------------
# The parser
# ---------------------------------------------------------------------------


class NSDBParser:
    """Turn an NSDB descriptor page into an :class:`NSDBRecord`.

    The class is stateless; a single instance can be reused for any number of
    datasets and may safely be shared between threads.

    Examples:
        >>> parser = NSDBParser()
        >>> record = parser.parse_file("data/raw/nm0001/nm0001.html")
        >>> record.planet["name"]
        'Neptune'
        >>> record.primary_observatory_code
        673
    """

    # ------------------------------------------------------------------
    # Generic tokenisers: text in, structure out
    # ------------------------------------------------------------------

    @staticmethod
    def normalise_heading(line: str) -> str | None:
        """Return the canonical section name if *line* is a section heading.

        A heading is a single token, optionally followed by a period, and never
        contains a colon. Requiring a single token is what keeps bibliography
        lines such as ``no. 404, Berkeley`` from being mistaken for headings.

        Args:
            line: One line of the descriptor's ``<pre>`` block.

        Returns:
            The canonical section name, or ``None`` if the line is not a
            heading.
        """
        text = line.strip()
        if not text or ":" in text:
            return None
        cleaned = text.rstrip(".").strip()
        if not cleaned or any(character.isspace() for character in cleaned):
            return None
        return SECTION_ALIASES.get(cleaned.lower())

    @classmethod
    def split_sections(cls, text: str) -> dict[str, str]:
        """Split the ``<pre>`` text into its sections, keyed by canonical name.

        An unrecognised heading does **not** terminate the section being read.
        That matters for ``nm0036``, which legitimately omits ``Informations.``
        entirely — a parser that ended the current section at any heading-like
        line would drop the rest of the Contents block there.

        Args:
            text: The descriptor's ``<pre>`` text.

        Returns:
            Raw section text by canonical name. Sections absent from the input
            are absent from the result.
        """
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

        boundaries: list[tuple[int, str]] = []
        for index, line in enumerate(lines):
            name = cls.normalise_heading(line)
            if name is not None:
                boundaries.append((index, name))

        sections: dict[str, str] = {}
        for position, (start, name) in enumerate(boundaries):
            end = boundaries[position + 1][0] if position + 1 < len(boundaries) else len(lines)
            body = "\n".join(lines[start + 1 : end]).strip()
            # First occurrence wins, so a repeated heading cannot clobber a
            # section that was already read.
            sections.setdefault(name, body)
        return sections

    @staticmethod
    def parse_key_value_block(text: str) -> dict[str, str | list[str]]:
        """Parse a ``key: value`` block, joining indented continuation lines.

        Single-line values are returned as strings; multi-line values as lists
        of strings in file order. A value may itself contain colons — everything
        after the first one is part of the value.

        Args:
            text: The section body.

        Returns:
            Key to value. Keys are stripped but not case-folded, so the caller
            can see exactly what the source said.

        Raises:
            ValueError: If the same key appears twice in one section, which
                would silently discard the earlier value.
        """
        result: dict[str, str | list[str]] = {}
        current_key: str | None = None
        current_values: list[str] = []

        def finalise() -> None:
            nonlocal current_key, current_values
            if current_key is not None:
                result[current_key] = (
                    current_values[0] if len(current_values) == 1 else list(current_values)
                )
                current_key, current_values = None, []

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                # A blank line terminates the field being read. NSDB uses a
                # blank line to close a block, and treating it as a
                # continuation is what let nm0020's bibliography be absorbed
                # into its observatory list. No legitimate field value in the
                # 83 real datasets spans a blank line.
                finalise()
                continue

            try:
                parsed = _FIELD.parse_string(line)
            except pp.ParseException:
                # Not a field declaration: an indented continuation of the
                # previous field, or leading prose that has no owner.
                if current_key is not None:
                    current_values.append(line)
                continue

            key = parsed.key.strip()
            finalise()
            if key in result:
                raise ValueError(f"Duplicate key {key!r} in section.")
            current_key = key
            current_values = [parsed.value.strip()]

        finalise()
        return result

    @staticmethod
    def parse_format_block(text: str) -> dict[int, str]:
        """Parse the Format section into a column index to description mapping.

        Parsing stops at the first rule of hyphens. Everything after it is a
        worked example of the data layout, and several real datasets publish an
        example row that starts with a number — ``1903  2 16  8 45 43  272.99``
        in ``nm0076``, for instance. Treating such a row as a column
        declaration produced bogus entries (indices 65, 197 and 272 across five
        datasets) that then propagated into the dataframe column names.

        Args:
            text: The Format section body.

        Returns:
            Column index (1-based) to description.
        """
        columns: dict[int, str] = {}
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if FORMAT_COLUMN_SEPARATOR.match(line):
                break
            match = _FORMAT_ENTRY.match(line)
            if match:
                # NSDB pads the label column with runs of spaces for alignment
                # (``Year   of the moment``); collapse them so the description
                # reads as prose. The existing generated configs already have
                # them collapsed, so this also keeps the contract stable.
                description = re.sub(r"\s+", " ", match.group(2)).strip()
                columns[int(match.group(1))] = description
        return columns

    # ------------------------------------------------------------------
    # Domain extraction: NSDB's own vocabulary
    # ------------------------------------------------------------------

    @staticmethod
    def parse_planet(value: str | list[str] | None) -> dict[str, Any] | None:
        """Parse ``8 - Neptune`` into ``{"number": 8, "name": "Neptune"}``."""
        text = _as_scalar(value)
        if not text:
            return None
        match = _PLANET_ENTRY.match(text)
        if match:
            return {"number": int(match.group(1)), "name": match.group(2).strip()}
        return {"number": _first_int(text), "name": text}

    @staticmethod
    def parse_satellites(value: str | list[str] | None) -> dict[str, dict[str, Any]]:
        """Parse satellite lines into a short-name keyed mapping.

        Accepts ``N2-Nereid   :174``, ``N1 - Triton : 10`` and a bare
        designation with no count. Several lines are merged rather than the last
        one winning.

        Args:
            value: The ``satellites`` field value.

        Returns:
            Short name to ``{"designation", "number_of_observations"}``.
        """
        satellites: dict[str, dict[str, Any]] = {}
        for entry in _as_lines(value):
            designation = entry
            count: int | None = None
            if ":" in entry:
                designation, count_text = entry.split(":", 1)
                designation = designation.strip()
                count = _first_int(count_text)
            if not designation:
                continue
            short_name = designation.split("-")[-1].strip() if "-" in designation else designation
            satellites[short_name] = {
                "designation": designation,
                "number_of_observations": count,
            }
        return satellites

    @staticmethod
    def parse_dates(value: str | list[str] | None) -> dict[str, int] | None:
        """Parse a ``dates`` field into a first-start/last-end year pair.

        Real values include a single range (``1993-1998``), a single year
        (``1874``) and *discontinuous* ranges (``1898-1899, 1901-1902``). The
        last form used to be mis-parsed by stripping non-digits from the whole
        string, which fused ``1899`` and ``1901`` into the year ``18991901``.
        Multiple ranges are now parsed separately, and the returned span is the
        outer envelope.

        Args:
            value: The ``dates`` field value.

        Returns:
            ``{"start_year", "end_year"}``, or ``None`` when no year is present.
        """
        text = _as_scalar(value)
        if not text:
            return None

        starts: list[int] = []
        ends: list[int] = []
        for part in text.split(","):
            part = part.strip()
            if not part:
                continue
            match = _DATE_RANGE.match(part)
            if match:
                starts.append(int(match.group(1)))
                ends.append(int(match.group(2)))
                continue
            year = _BARE_YEAR.match(part)
            if year:
                starts.append(int(year.group(1)))
                ends.append(int(year.group(1)))
                continue
            years = _YEAR.findall(part)
            if years:
                starts.append(int(years[0]))
                ends.append(int(years[-1]))

        if not starts:
            return None
        return {"start_year": min(starts), "end_year": max(ends)}

    @staticmethod
    def parse_observatory_entries(
        value: str | list[str] | None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Parse observatory entries, returning those that did not match.

        NSDB is not consistent about this field. Four forms occur in real data:

        ============================  ==========================
        Form                          Example
        ============================  ==========================
        ``NNN - Name``                ``083 - Golosseevo-Kiev``
        ``NNN Name`` (no dash)        ``999 Bordeaux-Floirac``
        ``XNN - Name``                ``H80 - Halsted observatory``
        ``Name`` (no code)            ``Cambridge``
        ============================  ==========================

        All four are accepted. An entry with no code yields ``code: None``
        rather than being dropped, because the name is still meaningful and
        discarding it would lose the dataset's only positional information.

        Args:
            value: The ``observatory`` field value.

        Returns:
            A tuple of (observatories, unmatched lines). The second element is
            normally empty; a non-empty value signals prose that reached this
            field, which the caller surfaces as a warning.
        """
        observatories: list[dict[str, Any]] = []
        unmatched: list[str] = []
        for entry in _as_lines(value):
            match = (
                _OBSERVATORY_ENTRY.match(entry)
                or _OBSERVATORY_ENTRY_ALPHANUMERIC.match(entry)
                or _OBSERVATORY_ENTRY_NO_DASH.match(entry)
            )
            if match:
                code: int | str = match.group(1)
                if code.isdigit():
                    code = int(code)
                observatories.append({"code": code, "name": match.group(2).strip()})
                continue

            name_only = _OBSERVATORY_ENTRY_NAME_ONLY.match(entry)
            if name_only:
                observatories.append({"code": None, "name": name_only.group(1).strip()})
                continue

            unmatched.append(entry)
        return observatories, unmatched

    @staticmethod
    def parse_telescope_entry(entry: str) -> dict[str, Any]:
        """Parse one telescope entry.

        Two layouts occur. In the first the leading number is the observatory
        code, as in ``083 - DL: The Tepfer Double Long-Focus Astrograph``. In
        the second it is a telescope index and the observatory code is embedded
        in the description, as in ``1 - Reflector, D=156 cm (at the Sheshan
        Station, code 337)``.

        Args:
            entry: One telescope line.

        Returns:
            ``{"code", "name", "description", "index"}``.
        """
        head, _, rest = entry.partition("-")
        index = _first_int(head)
        rest = rest.strip()
        if ":" in rest:
            short_name, _, description = rest.partition(":")
            short_name, description = short_name.strip(), description.strip()
        else:
            short_name, description = rest, ""

        embedded = _EMBEDDED_CODE.search(entry)
        code = int(embedded.group(1)) if embedded else index

        return {
            "code": code,
            "name": short_name,
            "description": description,
            "index": index,
        }

    @classmethod
    def parse_telescopes(cls, value: str | list[str] | None) -> list[dict[str, Any]] | str | None:
        """Parse the ``telescope`` field.

        A dataset that prefixes its telescope entries with observatory codes is
        describing several instruments, and is parsed structurally. A single
        free-text description such as ``Reflector, D = 0.61 m, f/16`` is kept as
        a string.

        Args:
            value: The ``telescope`` field value.

        Returns:
            A list of telescope dicts, a plain string, or ``None`` when absent.
        """
        lines = _as_lines(value)
        if not lines:
            return None
        if any(_TELESCOPE_ENTRY.match(line) for line in lines):
            telescopes: list[dict[str, Any]] = []
            previous_code: int | str | None = None
            for line in lines:
                entry = cls.parse_telescope_entry(line)
                if entry["code"] is None:
                    # A continuation line lists another instrument from the same
                    # observatory and repeats no code of its own.  ``sm0079``
                    # writes ``083 - DL: ...`` then ``- DW: ...`` on the next
                    # line, where both instruments are at code 083.  Inheriting
                    # the preceding code is what the layout means; leaving it
                    # None rejects the dataset.
                    entry["code"] = previous_code
                else:
                    previous_code = entry["code"]
                telescopes.append(entry)
            return telescopes
        return re.sub(r"\s+", " ", " ".join(lines)).strip() or None

    @staticmethod
    def parse_telescope_index(
        format_columns: dict[int, str],
        telescopes: list[dict[str, Any]] | str | None,
    ) -> dict[str, int | None]:
        """Map a data column's telescope value to an observatory code.

        Two cases occur in real data. Either the column enumerates telescope
        indices that name telescopes listed in the descriptor (``nm0083``), or
        the column holds observatory codes directly (``nm0019``), in which case
        the mapping is the identity.

        Args:
            format_columns: Parsed Format section.
            telescopes: Parsed telescope list, if any.

        Returns:
            Data column value (as a string) to observatory code. Empty when no
            suitable column exists.
        """
        if not isinstance(telescopes, list):
            return {}

        selector: str | None = None
        for index in sorted(format_columns):
            label = format_columns[index]
            lowered = label.lower()
            if "telescope" in lowered or "observatory" in lowered:
                selector = label
                break
        if selector is None:
            return {}

        lowered = selector.lower()

        # The column already holds observatory codes.
        if "observatory" in lowered and "telescope" not in lowered:
            return {code: int(code) for code in re.findall(r"\b(\d{3})\b", selector)}

        # The column holds telescope indices; resolve each through its name.
        mapping_text = selector.split(":", 1)[1] if ":" in selector else selector
        name_to_code = {
            telescope["name"]: telescope.get("code")
            for telescope in telescopes
            if telescope.get("name")
        }
        index_to_code: dict[str, int | None] = {}
        for part in mapping_text.split(","):
            entry = part.strip()
            match = re.match(r"^(\d+)\s*-\s*(.+)$", entry)
            if match is None:
                # A label with no colon puts its own leading words in front of
                # the first entry - ``Telescope (1 - P26, 2 - PNA)`` - so drop
                # the opening bracket and retry.  Continuation fragments such as
                # ``D/f=0.4/5.5m`` have no bracket and stay unmatched, which is
                # what keeps them out of the mapping.
                entry = re.sub(r"^[^\d]*\(", "", entry, count=1)
                match = re.match(r"^(\d+)\s*-\s*(.+)$", entry)
            if match:
                # The final entry of a comma-separated list is often followed by
                # the closing parenthesis of the column label - ``..., 4 - Z600)``
                # - so strip trailing punctuation before resolving the name.
                name = match.group(2).strip().rstrip(").,;:")
                index_to_code[match.group(1)] = _resolve_telescope_code(name_to_code, name)
        return index_to_code

    @staticmethod
    def fuse_observables(
        observation_type: str | list[str] | None,
        coordinates: str | list[str] | None,
        receptor: str | list[str] | None,
    ) -> str | None:
        """Build the fused observation type the factories are registered under.

        ``absolute`` + ``absolute`` + ``CCD`` becomes
        ``absolute_absolute_CCD_nsdb``. Spaces in the coordinate kind become
        underscores. This string is a load-bearing contract: it is the key in
        the dataset-factory registry, and all 82 existing generated configs use
        it, including the source's own spelling mistakes (``photograpihc``,
        ``no inf``), which are preserved rather than corrected.

        Args:
            observation_type: The ``type`` field, e.g. ``absolute``.
            coordinates: The ``coordinates`` field, e.g. ``X,Y``.
            receptor: The ``receptor`` field, e.g. ``CCD``.

        Returns:
            The fused type, or ``None`` if any component is missing.
        """
        kind = _as_scalar(observation_type)
        coordinate_kind = _as_scalar(coordinates)
        detector = _as_scalar(receptor)
        if not kind or not detector:
            return None
        coordinate_kind = (coordinate_kind or "").replace(" ", "_")
        return f"{kind}_{coordinate_kind}_{detector}_nsdb"

    #: Informations keys that map onto config names. ``telescope`` and
    #: ``relative to`` are handled separately because they are structured.
    INFORMATION_FIELDS: dict[str, str] = {
        "reference frame": "reference_frame",
        "center of frame": "center_of_frame",
        "centre of frame": "centre_of_frame",
        "epoch of equinox": "epoch_of_equinox",
        "time scale": "time_scale",
        "reduction": "reduction",
        "coordinates": "coordinates",
        "diff. refraction": "diff_refraction",
        "receptor": "receptor",
        "observers": "observers",
        "data included in standard data file": "data_included_in_standard_data_file",
    }

    @classmethod
    def parse_informations(cls, block: dict[str, str | list[str]]) -> dict[str, Any]:
        """Map an Informations block onto its config names.

        Args:
            block: Output of :meth:`parse_key_value_block`.

        Returns:
            Config-name keyed mapping containing ``relative_to`` when present.
        """
        parameters: dict[str, Any] = {}
        for key, value in block.items():
            normalised = re.sub(r"\s+", " ", key.strip().lower())

            if normalised == "relative to":
                designation, _, count_text = (_as_scalar(value) or "").partition(":")
                parameters["relative_to"] = {
                    "designation": designation.strip(),
                    "number_of_observations": _first_int(count_text) if count_text else None,
                }
                continue

            field_name = cls.INFORMATION_FIELDS.get(normalised)
            if field_name is not None:
                parameters[field_name] = _as_scalar(value)
                continue

            logger.debug("Ignoring unrecognised Informations key %r.", key)

        # A "centre of frame" naming is exposed under both spellings.
        if "centre_of_frame" in parameters and "center_of_frame" not in parameters:
            parameters["center_of_frame"] = parameters["centre_of_frame"]
        return parameters

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------

    @staticmethod
    def extract_pre_text(html: str | bytes) -> str:
        """Extract the descriptor text from an HTML document.

        The ``<pre>`` block is taken with an empty separator, so the text is
        exactly what the source wrote.  Joining with a newline instead would
        insert one at every tag, which tears an inline anchor out of the
        sentence it belongs to: ``The data were taken from <a>Gaia Archive</a>.``
        (nm0089) would become three lines, and the bibcode anchor that follows
        most bibliography entries would become a line of its own.

        Args:
            html: Full HTML, or the already-extracted ``<pre>`` text.

        Returns:
            The text of the ``<pre>`` block, or the whole document's text when
            there is no ``<pre>``.

        Raises:
            ValueError: If a ``<pre>`` block is present but empty.
        """
        if isinstance(html, bytes):
            html = html.decode("utf-8", errors="replace")

        lowered = html.lower()
        if "<pre" not in lowered and "<html" not in lowered and "<head" not in lowered:
            # Already the bare descriptor text.
            return html

        soup = bs4.BeautifulSoup(html, "html.parser")
        node = soup.find("pre")
        if node is None:
            return soup.get_text("\n")
        text = node.get_text("")
        if not text.strip():
            raise ValueError("The <pre> block of the descriptor is empty.")
        return text

    @classmethod
    def recover_informations(
        cls, sections: dict[str, str]
    ) -> tuple[dict[str, str | list[str]], str | None, str | None]:
        """Find an Informations block that is missing its heading.

        ``nm0036`` publishes its astrometric metadata with no ``Informations.``
        heading at all — the fields simply follow the ``References.`` block.
        The block is identifiable by its key vocabulary rather than by position,
        so this scans the other sections for keys that only occur in
        Informations and returns them.

        The keys are specific enough for this to be safe: no bibliography entry
        is of the form ``reference frame: astrometric``. Note that a citation
        line may still contain a colon (a URL, for instance), but such lines do
        not begin with a ``[\\w .]+`` key, so they are ignored by the tokeniser.

        The recovered lines are also removed from the section they were found
        in.  Without that, ``nm0036``'s bibliography would carry its own
        astrometric metadata as trailing text, and every consumer that reads
        ``reference`` would see it.

        Args:
            sections: Output of :meth:`split_sections`.

        Returns:
            A tuple of (recovered block, name of the section it came from, that
            section's text with the recovered lines removed). The block is empty
            and the text ``None`` when nothing was recovered.
        """
        known = set(cls.INFORMATION_FIELDS) | {"relative to", "telescope"}

        for name, text in sections.items():
            if name == "informations":
                continue
            block = cls.parse_key_value_block(text)
            recovered = {
                key: value
                for key, value in block.items()
                if re.sub(r"\s+", " ", key.strip().lower()) in known
            }
            if recovered:
                return recovered, name, cls._without_informations(text, known)
        return {}, None, None

    @staticmethod
    def _without_informations(text: str, known: set[str]) -> str:
        """Remove a heading-less Informations block from a section's text.

        The block is a contiguous run of ``key: value`` lines and their
        continuations.  It starts at the first line whose key is an Informations
        key and ends at the first blank line that is not followed by another
        such key, so a block that sits in the middle of a section is removed
        without taking the rest of the section with it.

        Args:
            text: The section body.
            known: Lowercased Informations keys.

        Returns:
            The section body with the block removed.
        """
        lines = text.splitlines()

        def is_key(line: str) -> bool:
            key, separator, _ = line.partition(":")
            if not separator:
                return False
            return re.sub(r"\s+", " ", key.strip().lower()) in known

        start = next((index for index, line in enumerate(lines) if is_key(line)), None)
        if start is None:
            return text

        end = len(lines)
        for index in range(start, len(lines)):
            if lines[index].strip():
                continue
            following = next(
                (line for line in lines[index + 1 :] if line.strip()), None
            )
            if following is None or not is_key(following):
                end = index
                break

        return "\n".join(lines[:start] + lines[end:]).strip()

    @classmethod
    def recover_reference(cls, contents: str) -> tuple[str, str] | None:
        """Find a bibliography that is missing its heading.

        ``nm0020``, ``nm0060`` and ``nm0069`` publish their citation with no
        ``Reference.`` heading at all: it is simply the last block of the
        Contents section, separated from the ``observatory:`` field by a blank
        line.  Left there it is absorbed into the observatory field's
        continuation lines and lost.

        The block is identified by shape rather than by position: it is the last
        blank-line separated block, it declares no ``key: value`` field, and it
        states a four-digit year.  Across the 83 descriptors this fires on
        exactly those three and on nothing else.

        Args:
            contents: The Contents section body.

        Returns:
            A tuple of (bibliography, remaining Contents text), or ``None`` when
            the section holds no orphan bibliography.
        """
        blocks = re.split(r"\n\s*\n", contents)
        if len(blocks) < 2:
            return None

        candidate = blocks[-1]
        lines = [line.strip() for line in candidate.splitlines() if line.strip()]
        if not lines:
            return None
        if any(_KEY_LINE.match(line) for line in lines):
            return None
        if not any(_YEAR.search(line) for line in lines):
            return None

        return candidate.strip(), "\n\n".join(blocks[:-1]).strip()

    @staticmethod
    def parse_reference_ranges(comments: str | None) -> list[ReferenceRange]:
        """Extract the row ranges a descriptor attributes to its papers.

        A dataset that cites several papers usually says which observations came
        from which, in its ``Comments`` section.  The ranges are 1-based over the
        data file's rows in file order, and the reference index is 1-based over
        the bibliography in the order :meth:`parse_references` returns it.

        Two quirks of the source are resolved here rather than at the call site:

        * ``nm0037`` states ``1-17``, ``17-75``, ``75-100``, so rows 17 and 75
          are claimed twice.  The source is boundary-inclusive, so the first
          range that claims a row wins.
        * ``nm0033`` states ``1-161`` and ``163-331``, leaving row 162
          unassigned.  It is left uncovered rather than guessed at, and the
          caller falls back to the dataset-level citation.

        Args:
            comments: The descriptor's ``Comments`` section body, or ``None``.

        Returns:
            One range per stated block, in file order.  Empty when the section
            states none, which is the case for the three datasets whose papers
            are continuations of one observing programme rather than per-paper
            blocks.
        """
        if not comments:
            return []

        ranges: list[ReferenceRange] = []
        for first, last, index in _REFERENCE_RANGE.findall(comments):
            start, end = int(first), int(last)
            if end < start:
                logger.warning(
                    "Ignoring reversed reference range %d-%d in the comments.", start, end
                )
                continue
            ranges.append(ReferenceRange(first=start, last=end, index=int(index)))
        return ranges

    @classmethod
    def parse_references(cls, text: str | None) -> list[ReferenceEntry]:
        """Split a bibliography section into its individual publications.

        NSDB writes the section as free text, and the layout varies: entries may
        be numbered (``1.``, ``10.``), separated by a blank line, or run together
        with nothing but the bibcode line between them.  Three rules cover the
        corpus, and each is deliberately narrow so that a wrapped author list or
        a multi-line title is not mistaken for a new entry:

        * a numbered line starts a new entry;
        * a line stating a parenthesised year starts a new entry when the entry
          being read already states one;
        * a line following a bibcode starts a new entry.

        Args:
            text: The reference section body, or ``None``.

        Returns:
            One entry per publication, in file order. Empty when the section is
            absent or holds no text.
        """
        if not text or not text.strip():
            return []

        groups: list[list[str]] = []
        current: list[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            starts_entry = bool(current) and (
                bool(_REFERENCE_NUMBER.match(line))
                or (
                    bool(_REFERENCE_YEAR.search(line))
                    and any(_REFERENCE_YEAR.search(seen) for seen in current)
                    and not _BIBCODE.match(line)
                    and not _REFERENCE_VOLUME.search(line)
                    and not _REFERENCE_PAGES.search(line)
                )
                or (
                    any(_BIBCODE.match(seen) for seen in current)
                    and not _BIBCODE.match(line)
                )
            )
            if starts_entry:
                groups.append(current)
                current = [line]
            else:
                current.append(line)
        if current:
            groups.append(current)

        return [cls._reference_entry(group) for group in groups]

    @classmethod
    def _reference_entry(cls, lines: list[str]) -> ReferenceEntry:
        """Build one :class:`ReferenceEntry` from its lines.

        Args:
            lines: The entry's non-empty stripped lines, in file order.

        Returns:
            The parsed entry. Fields the text does not state are left ``None``.
        """
        text = "\n".join(lines)
        joined = " ".join(lines)

        bibcode = next(
            (unquote(line) for line in lines if _BIBCODE.match(unquote(line))), None
        )
        doi = next((match.group(1).rstrip(".") for match in _DOI.finditer(joined)), None)
        arxiv = next((match.group(1) for match in _ARXIV.finditer(joined)), None)

        year = cls._reference_year(joined, bibcode)
        journal = cls._reference_journal(lines)
        author_lines = cls._reference_author_lines(lines)
        # An entry with no year, no journal and no bibcode is prose - "The data
        # were taken from Gaia Archive." - not a citation, so it has no author
        # list to recover and no label to derive.
        authors = None
        if year is not None or journal or bibcode:
            authors = _REFERENCE_YEAR.sub("", " ".join(lines[:author_lines]))
            authors = _REFERENCE_NUMBER.sub("", authors).strip().rstrip(",;.").strip()
            authors = re.sub(r"\s+", " ", authors) or None

        volume = next((match.group(1) for match in _REFERENCE_VOLUME.finditer(joined)), None)
        pages = next((match.group(1) for match in _REFERENCE_PAGES.finditer(joined)), None)

        return ReferenceEntry(
            text=text,
            authors=authors,
            year=year,
            title=cls._reference_title(lines, author_lines),
            journal=journal,
            volume=volume,
            pages=pages,
            bibcode=bibcode,
            doi=doi,
            arxiv=arxiv,
            citation=f"{authors} ({year})" if authors and year else None,
            apa_citation=apa_citation(authors, year),
        )

    @staticmethod
    def _reference_year(joined: str, bibcode: str | None) -> int | None:
        """Return an entry's publication year.

        Three spellings occur: a parenthesised year after the author list
        (``Veiga C.H. (1996)``), a year standing alone between periods
        (``Icarus. 2020. Volume 343``), and no year at all, in which case the
        bibcode's leading four digits are the only statement of it.

        Args:
            joined: The entry's lines joined into one string.
            bibcode: The entry's bibcode, when it has one.

        Returns:
            The year, or ``None`` when the entry states none.
        """
        match = _REFERENCE_YEAR.search(joined) or _REFERENCE_DOTTED_YEAR.search(joined)
        if match:
            return int(match.group(1))
        return int(bibcode[:4]) if bibcode else None

    @staticmethod
    def _reference_author_lines(lines: list[str]) -> int:
        """Return how many of an entry's leading lines hold the author list.

        NSDB writes the authors first and closes the list with the parenthesised
        year (``Veiga C.H. (1996)``).  A long list wraps, and every line but the
        last ends mid-list, so the block is extended while the line ends in a
        comma or a conjunction.  ``nm0019`` wraps ten authors over two lines.
        """
        count = 1
        while (
            count < len(lines)
            and not _REFERENCE_YEAR.search(lines[count - 1])
            and lines[count - 1].rstrip().endswith((",", " and", " &"))
        ):
            count += 1
        return count

    @staticmethod
    def _reference_title(lines: list[str], author_lines: int) -> str | None:
        """Return the article title, when the entry states one.

        NSDB writes the author list, then the title, then the journal, so the
        title is whatever sits between the two.  It is joined back into one
        string because a long title wraps over several lines (``nm0004`` uses
        two).  An entry that goes straight from the authors to the journal
        states no title, and ``None`` is returned rather than a guess.

        Args:
            lines: The entry's non-empty stripped lines, in file order.
            author_lines: How many leading lines hold the author list.
        """
        journal_index = NSDBParser._reference_journal_index(lines)
        end = len(lines) if journal_index is None else journal_index
        title = " ".join(
            line
            for line in lines[author_lines:end]
            if not _BIBCODE.match(unquote(line))
            and not _DOI.search(line)
            and not _ARXIV.search(line)
        ).strip()
        return title or None

    @staticmethod
    def _reference_journal_index(lines: list[str]) -> int | None:
        """Return the index of the line naming the journal, or ``None``.

        The journal is the line carrying the volume or the page range, or the
        line immediately before it when the volume sits on a line of its own -
        ``nm0015`` writes the journal name and then ``V. 376. P. 1707-1710.``
        beneath it.
        """
        for index, line in enumerate(lines):
            if _REFERENCE_VOLUME.search(line) or _REFERENCE_PAGES.search(line):
                if _REFERENCE_VOLUME.split(line)[0].strip().rstrip(".,;:"):
                    return index
                return index - 1 if index else None
        return None

    @staticmethod
    def _reference_journal(lines: list[str]) -> str | None:
        """Return the journal name, when the entry states one.

        NSDB writes the journal as the line that carries the volume or the page
        range, with the volume and pages stripped off: ``Astronomical Journal.
        V. 95. P. 1562-1566.`` becomes ``Astronomical Journal``.
        """
        index = NSDBParser._reference_journal_index(lines)
        if index is None or index < 0:
            return None
        name = _REFERENCE_VOLUME.split(lines[index])[0]
        name = _REFERENCE_PAGES.split(name)[0]
        name = _REFERENCE_DOTTED_YEAR.sub("", name)
        name = name.strip().rstrip(".,;:").strip()
        return name or None

    def parse(self, html: str | bytes, identifier: str | None = None) -> NSDBRecord:
        """Parse a descriptor page into a record.

        Args:
            html: The descriptor HTML, or its ``<pre>`` text.
            identifier: Dataset name. When omitted, the document's ``<title>``
                is used, falling back to ``"unknown"``.

        Returns:
            The parsed :class:`NSDBRecord`.

        Raises:
            ValueError: If the ``Contents.`` or ``Format.`` section is missing,
                or the Format section declares no columns. Those make the
                record unusable, so failing loudly is better than emitting a
                config that cannot be read.
        """
        text = self.extract_pre_text(html)
        sections = self.split_sections(text)

        if identifier is None:
            identifier = self._title_of(html) or "unknown"

        if "contents" not in sections:
            raise ValueError(
                f"Descriptor for {identifier!r} has no Contents. section; found {sorted(sections)}."
            )
        if "format" not in sections:
            raise ValueError(
                f"Descriptor for {identifier!r} has no Format. section; found {sorted(sections)}."
            )

        if "informations" not in sections:
            # A few datasets omit the heading. Try to recover the block from
            # wherever it actually landed before giving up on the metadata.
            informations_block, source, cleaned = self.recover_informations(sections)
            if informations_block:
                logger.warning(
                    "Descriptor for %s has no Informations. heading; recovered "
                    "the astrometric metadata from the %s. section instead.",
                    identifier,
                    source,
                )
                sections[source] = cleaned
            else:
                logger.warning(
                    "Descriptor for %s has no Informations. section and none "
                    "could be recovered; astrometric metadata (frame, equinox, "
                    "time scale) will be missing.",
                    identifier,
                )
        else:
            informations_block = self.parse_key_value_block(sections["informations"])

        contents_block = self.parse_key_value_block(sections["contents"])

        if "reference" not in sections:
            # Three datasets publish their bibliography with no heading at all,
            # as the last block of the Contents section. Recover it before the
            # Contents block is parsed, so the bibliography is not mistaken for
            # a continuation of the observatory field.
            orphan = self.recover_reference(sections["contents"])
            if orphan is not None:
                sections["reference"], sections["contents"] = orphan
                contents_block = self.parse_key_value_block(sections["contents"])
                logger.warning(
                    "Descriptor for %s has no Reference. heading; recovered the "
                    "bibliography from the end of the Contents. section.",
                    identifier,
                )

        format_columns = self.parse_format_block(sections["format"])
        if not format_columns:
            raise ValueError(f"Format section for {identifier!r} declares no numbered columns.")

        parameters = self.parse_informations(informations_block)
        observatories, unmatched = self.parse_observatory_entries(contents_block.get("observatory"))
        telescopes = self.parse_telescopes(informations_block.get("telescope"))
        if unmatched:
            logger.warning(
                "Descriptor for %s: %d observatory line(s) did not match the "
                "'NNN - Name' form and were dropped: %s",
                identifier,
                len(unmatched),
                unmatched[:3],
            )

        return NSDBRecord(
            identifier=identifier,
            sections=sections,
            contents=contents_block,
            informations=informations_block,
            format_columns=format_columns,
            planet=self.parse_planet(contents_block.get("planet")),
            satellites=self.parse_satellites(contents_block.get("satellites")),
            total_number=_first_int(_as_scalar(contents_block.get("total number")) or ""),
            dates=self.parse_dates(contents_block.get("dates")),
            observatories=observatories,
            telescopes=telescopes,
            telescope_index=self.parse_telescope_index(format_columns, telescopes),
            observables=self.fuse_observables(
                contents_block.get("type"),
                parameters.get("coordinates"),
                parameters.get("receptor"),
            ),
            parameters=parameters,
            reference=sections.get("reference") or None,
            references=self.parse_references(sections.get("reference")),
            reference_ranges=self.parse_reference_ranges(sections.get("comments")),
            comments=sections.get("comments") or None,
            unparsed_observatory_lines=unmatched,
        )

    def parse_file(self, path: str | Path, identifier: str | None = None) -> NSDBRecord:
        """Parse a descriptor file from disk.

        The file is decoded by :func:`decode_descriptor`, which handles the two
        cp1252 descriptors as well as the UTF-8 majority.

        Args:
            path: Path to the ``.html`` descriptor.
            identifier: Dataset name. Defaults to the file's stem.

        Returns:
            The parsed :class:`NSDBRecord`.
        """
        path = Path(path)
        return self.parse(decode_descriptor(path.read_bytes()), identifier=identifier or path.stem)

    @staticmethod
    def _title_of(html: str | bytes) -> str | None:
        """Return the document's ``<title>`` text, if any."""
        if isinstance(html, bytes):
            html = html.decode("utf-8", errors="replace")
        match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
        if not match:
            return None
        title = bs4.BeautifulSoup(match.group(1), "html.parser").get_text(strip=True)
        return title or None
