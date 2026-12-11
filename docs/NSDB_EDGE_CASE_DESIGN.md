# NSDB edge cases — where each one lives

Companion documents: [requirements](./NSDB_PORT_REQUIREMENTS.md) · [design](./NSDB_PORT_DESIGN.md) · [plan](./NSDB_PORT_DEVELOPMENT_PLAN.md)

Status: draft for review. No code has been written.

---

## 1. The short answer

**No, not a class per dataset.** A class per dataset is the wrong shape for this
problem, and it would make discoverability *worse*, not better.

The reason is in the corpus. Of the 16 work items in the unread-datasets survey,
only **seven** are genuinely about one dataset. The other nine are shared fixes:
three alias gaps, three column-selection bugs, one missing file format, and two
parser-tolerance issues. A class per dataset would scatter those nine shared fixes
across per-dataset code and leave the real bugs exactly where they are.

What you want is **two mechanisms with a hard rule about what may go in each**, plus
a census of the datasets that cannot be read at all.

---

## 2. The two mechanisms

**An alias table is a dictionary.** It maps a string that appears in a descriptor to
a concept in our code. It answers *"what does this word mean?"* It is keyed on text
and never mentions a dataset.

**An override is a correction.** It states that one specific dataset's data
contradicts its own descriptor. It answers *"the descriptor says X, but the file
actually contains Y."* It is keyed on an identifier and cannot be written without
one.

### The test

> **Can you write the entry without naming a dataset?**

- "`geoocentre` means geocentric" — yes. → **alias**
- "`um0053`'s P column uses `999.99` as its sentinel, not the declared `999.9`" —
  no, the identifier is load-bearing. → **override**

If the entry would still make sense as a line in a glossary, it is an alias. If it
is meaningless without an identifier attached, it is an override.

### Side by side

| | Alias table | Override |
|---|---|---|
| **Keyed on** | a string from the descriptor | a dataset identifier |
| **Scope** | global — one table, all datasets | one dataset |
| **Is a** | translation | correction |
| **Adding an entry** | can only help; new datasets benefit automatically | helps exactly one dataset |
| **If you delete it** | datasets using that string fail loudly | one dataset silently produces wrong numbers |
| **Needs review because** | the mapping might be wrong | the claim about the data might be wrong |
| **Lives in** | `aliases/*.py` | `overrides/<planet>.py` |

### Why the separation is worth the ceremony

Not because the code differs — both are just dicts. Because **the review standard
differs**. An alias entry says "I believe this word means this". Cheap to verify,
safe to add. An override says "I believe this file contradicts its descriptor". That
is a claim about data integrity, and it needs someone to look at the numbers.

Different claims deserve different files, so a reviewer knows which kind of scrutiny
to apply.

### What goes wrong if you swap them

**Alias put in an override** — you would write 82 entries saying "this dataset spells
it `centre`". Duplicated 82 times, and the 84th dataset to arrive breaks because
nobody added its entry. The rule was never about the dataset.

**Override put in an alias** — this is the dangerous direction. You would write a
general rule like *"if a value looks like the declared sentinel but has an extra
digit, treat it as the sentinel."* That is a heuristic. It works on `um0053` and
then silently corrupts a different dataset whose genuine measurement happens to be
`999.99`. The survey flagged exactly this risk.

Alias errors are loud (unknown string → raise). Override errors are contained (one
dataset). Mixing them up converts a loud failure into a silent one.

---

## 3. The layout

```mermaid
flowchart TB
    D["Dataset id"] --> O

    subgraph ov["overrides/ — per dataset, declarative"]
        O["overrides/&lt;planet&gt;.py<br/>one entry per dataset"]
        U["unsupported = 'reason'<br/>(a field on the entry)"]
    end

    subgraph al["aliases/ — global, keyed on text"]
        A["information.py<br/>frame_center.py<br/>time_scale.py<br/>units.py<br/>coordinates.py<br/>sections.py"]
    end

    O -->|"no entry"| A
    O -->|"unsupported set"| X["NSDBUnsupportedDatasetError"]
    A --> R["StandardFrame"]
```

There is no third mechanism. An earlier draft proposed a `Stage` tier for
corrections that need to inspect the data. It was cut: the one candidate
(`sm0034`'s per-row coordinate kinds) is a different code path inside the formatter,
not a different pipeline shape, and a stage protocol is a lot of machinery for one
dataset. If a genuinely different control flow is ever needed, that is a
workflow-engine problem (Snakemake), not a library problem.

### The smell test

> **If you are writing `if identifier == "..."` anywhere outside `overrides/`, that
> is a bug.**

That single rule is what keeps the 1,500-line formatter from growing back.

---

## 4. Alias tables

One module per concept, one table per module, no dataset identifiers anywhere.

```
tudatpy/data/nsdb/aliases/
├── information.py    # descriptor key → canonical key
├── frame_center.py   # 'geoocentre' → GEOCENTRIC
├── time_scale.py     # 'Grinwich' → UT1
├── units.py          # 'mas' → radians
├── coordinates.py    # coordinate label patterns → CoordinateKind
└── sections.py       # descriptor section aliases
```

Each is a table plus a lookup function that **raises on an unknown value** rather
than guessing. The existing code already does this correctly in places — the
`_COORDINATE_LABELS` tuple and `SECTION_ALIASES` dict are exactly the right shape;
they just live inside the formatter and parser instead of in an alias module.

### 4.1 Key aliases

The `centre`/`center` case is the clearest example, and the current code handles it
in the wrong place. Today both spellings map to *different* keys, and a fixup block
copies one onto the other:

```python
# nsdb_parser.py:837 — two keys for one concept
INFORMATION_FIELDS = {
    "center of frame": "center_of_frame",
    "centre of frame": "centre_of_frame",   # ← separate key
    ...
}

# nsdb_parser.py:878 — then a fixup
if "centre_of_frame" in parameters and "center_of_frame" not in parameters:
    parameters["center_of_frame"] = parameters["centre_of_frame"]
```

Because both keys can exist, three call sites downstream have to hedge:

```python
# nsdb_formatter.py:1243
frame_center_label = parameters.get("centre_of_frame") or parameters.get("center_of_frame")
# standard_frames.py:215
center = dataset_cfg.get("center_of_frame") or dataset_cfg.get("centre_of_frame") or ""
# voyager_source.py:209
dataset_cfg.get("centre_of_frame") or dataset_cfg.get("center_of_frame")
```

That `or` chain is the smell. It exists only because the parser did not normalise.
With one canonical key:

```python
# aliases/information.py — illustrative, not implemented
INFORMATION_KEYS = {
    "centre of frame": "center_of_frame",   # 82 datasets
    "center of frame": "center_of_frame",   # nm0017
    "reference frame": "reference_frame",
    "epoch of equinox": "epoch_of_equinox",
    "time scale": "time_scale",
    ...
}
```

The fixup block disappears and all three `or` chains collapse to a plain
`.get("center_of_frame")`. That is a net *deletion* of code, which is the sign the
fix is in the right place.

### 4.2 Value aliases

The value side has two genuine gaps today. Both currently degrade to
`FrameCenter.UNKNOWN` with only a `logger.warning` — exactly the R5 failure mode,
where a wrong frame centre silently propagates into the fit.

```
topocentre     -> TOPOCENTRIC   ✓
geocentric     -> GEOCENTRIC    ✓
geocentre      -> GEOCENTRIC    ✓
geoocentre     -> UNKNOWN       ✗  nm0077
Gaia           -> UNKNOWN       ✗  nm0087, nm0089
```

```python
# aliases/frame_center.py — illustrative, not implemented
FRAME_CENTERS = (
    (re.compile(r"topocent"),  FrameCenter.TOPOCENTRIC),
    (re.compile(r"geocent|geoocent"), FrameCenter.GEOCENTRIC),   # nm0077 typo
    (re.compile(r"barycent"),  FrameCenter.BARYCENTRIC),
    (re.compile(r"heliocent"), FrameCenter.HELIOCENTRIC),
    (re.compile(r"spacecraft|space craft|satellite|gaia"), FrameCenter.SPACECRAFT),
)
```

`geoocentre` appears in exactly one dataset and is still an alias — it is a
string→concept mapping, so cardinality is irrelevant. `Gaia` is a *semantic*
addition rather than a spelling fix, so it deserves a comment saying why it is
there, but it still belongs in the table.

### 4.3 Two rules for alias tables

- **Match full phrases, not substrings.** The survey is explicit that a loose `min`
  test collides `minutes of arc`, `minute of RA` and `Minimum`. Longest match wins.
- **A new alias is a one-line diff.** If adding `mas` requires touching a function
  body, the table is in the wrong place.

### 4.4 Where `units.py` should live

Probably not under `nsdb/`. Angular unit parsing is not NSDB-specific, and
`preprocessing/columns.py` already owns `relative_position_scale` and the two
conversion constants (`ARCSECOND_TO_RADIANS`, `SECONDS_OF_TIME_TO_RADIANS`). It
already raises rather than defaulting, which is the right behaviour.

Extending that function is a smaller change than creating a parallel table, and it
fixes the problem for every reader rather than just this one. The other five alias
modules are genuinely descriptor-format aliases and belong with the reader.

---

## 5. Overrides

### 5.1 The schema

One frozen dataclass with a small, fixed set of fields. Every field is optional;
an entry sets only what it needs.

```python
@dataclass(frozen=True)
class DatasetOverride:
    identifier: str
    note: str = ""                                  # why this entry exists, one sentence
    sentinel: SentinelFix | None = None             # declared vs observed
    telescope_index: dict[str, str] | None = None   # acronym → observatory code
    columns: dict[int, str] | None = None           # explicit names by position
    epoch_column: str | None = None                 # when the finder cannot infer it
    time_scale: str | None = None                   # when the descriptor is wrong
    units: dict[str, str] | None = None             # per-column unit override
    epoch_of_equinox: str | None = None             # when the label is misleading
    unsupported: str | None = None                  # cannot be read; here is why
```

Nine correction fields plus the identifier. That is the whole set of
per-dataset correction, and it covers every recoverable item in the survey. If a
future case does not fit, that is a signal to add a *field* — not to add a class.

Being honest about which fields are actually exercised today:

| Field | Used by | Status |
|---|---|---|
| `sentinel` | 21 datasets (item 0) | needed now |
| `telescope_index` | `sm0084` (item 2) | needed now |
| `columns` | items 8, 10, 12 | needed now |
| `epoch_column` | item 13 | needed now |
| `epoch_of_equinox` | `nm0081` (currently a hard-coded branch) | needed now |
| `unsupported` | 12 identifiers | needed now |
| `note` | every entry | needed now |
| `time_scale` | — | headroom |
| `units` | — | headroom |

Two fields are headroom. That is deliberate: `units` exists because a per-column
unit override is the honest escape hatch when a column label is ambiguous and the
alias table cannot resolve it, and `time_scale` because a descriptor can simply be
wrong about its scale. Both are cheap to carry and expensive to retrofit. But if
neither is used by the time the corpus is green, delete them — an unused field is a
place for a future heuristic to hide.

### 5.2 The files

One file per planetary system, entries in identifier order, each with a `note`:

```
tudatpy/data/nsdb/overrides/
├── __init__.py       # DatasetOverride, SentinelFix, OverrideRegistry
├── neptune.py
├── saturn.py
├── uranus.py
├── jupiter.py
├── mars.py
└── pluto.py
```

```python
# overrides/uranus.py — illustrative, not implemented
from . import DatasetOverride, SentinelFix

OVERRIDES: tuple[DatasetOverride, ...] = (
    DatasetOverride(
        "um0053",
        note="Descriptor declares the P sentinel as 999.9; the file writes 999.99.",
        sentinel=SentinelFix(declared=999.9, observed=999.99),
    ),
    DatasetOverride(
        "um0083",
        note="Separation is in revolutions of a micrometer screw; no calibration "
             "constant is published in the descriptor.",
        unsupported="micrometer-screw units with no published calibration",
    ),
    DatasetOverride(
        "um0134",
        note="Mutual-event timing, not a sky position.",
        unsupported="mutual-event timing; not a sky-position measurement",
    ),
)
```

That is the whole file. A user opens `overrides/uranus.py`, searches for `um0053`,
and sees the reason in one line. No digging.

### 5.3 What may **not** go in an override

This is the part that keeps the mechanism honest:

| Tempting | Why it is wrong | Where it belongs |
|---|---|---|
| "This dataset's RA column is picked wrong" | That is a finder bug affecting others too | Fix the finder in `formatter.py` |
| "This dataset uses `mas`" | Alias | `relative_position_scale` |
| "This dataset is fixed-width" | A format, not a fact | `FormatSpec.spans` |
| "This dataset has 4 coordinate modes per row" | Needs to inspect the data | A code path in `formatter.py` |

An override is for a fact that **cannot be derived from the descriptor or the data**
and applies to **exactly one dataset**. Anything else is a shared fix wearing a
disguise.

---

## 6. The one case that needs code

`sm0034` has four `coordinate_kind` values *per row* (absolute, X/Y, differential,
PA/sep) selected by a type code, with presence flags at fixed byte offsets. A single
dataset-wide `coordinate_kind` cannot express that.

This is **not** a new mechanism. It is a branch inside the formatter:

```python
# formatter.py — illustrative, not implemented
if record.format.has_per_row_kind:
    return _format_multi_mode(record, data, override, entry)
return _format_single_mode(record, data, override, entry)
```

Two functions and one `if`. An earlier draft proposed a `Stage` subclass and a
registry for this, which would have been ~150 lines of protocol to express a
branch. The branch is cheaper, and it is visible in the file where the formatting
happens rather than in a separate `stages/` directory.

The guard against this becoming a habit is the smell test in §3: if you find
yourself writing `if identifier == "..."`, it is a bug. `has_per_row_kind` is a
property of the *format*, not of the dataset, so it passes.

---

## 7. The unsupported census

Eight groups of datasets are genuinely unrecoverable — 12 identifiers in total,
since four of the rows cover several datasets each. They should not fail with a
stack trace, and they should not be silently skipped. They get an entry with
`unsupported="<reason>"`, which makes `overrides/` a **complete census**: every
dataset that needs attention appears exactly once, whether the answer is "here is
the fix" or "here is why there is no fix".

| Dataset | Reason |
|---|---|
| `um0103` | Descriptor says `???` — the source does not know what the data is |
| `jg0050/51/61/62`, `um0134` | Mutual-event timing, not a sky position |
| `um0083` | Micrometer-screw units, no published calibration |
| `nm0051` | One row, genuinely ambiguous meridian |
| `jg0058/64/68/120` | Angle with no separation; incomplete by the source's own admission |

`reader.dataset("um0083")` raises `NSDBUnsupportedDatasetError` with that string in
the message. `capabilities()` counts them. Nothing is hidden.

---

## 8. How a user finds out why their dataset is different

Three entry points, in increasing order of detail:

```python
reader.dataset("um0053").describe()
# um0053  uranus/main  296 positions
#   override: sentinel declared 999.9, observed 999.99
#   aliases:  frame_center 'geocentre' -> GEOCENTRIC
#   source:   imcce, fetched 2026-11-27

reader.explain("um0053")
# prints the DatasetOverride entry verbatim, plus which alias entries fired

reader.overrides("uranus")
# prints the whole per-system table, including unsupported entries
```

And the docs page carries a **generated table** of every override, built from the
registry at build time so it cannot go stale. That is the "clear place" — one page,
one row per dataset, one sentence of why.

---

## 9. Keeping it honest

Four tests, all cheap:

1. **Every key is a real dataset.** Assert each `identifier` in `overrides/` exists
   in the live catalogue. Catches typos and datasets that were removed upstream.
   Runs under `remote_data`; the offline variant checks against the checked-in
   capability JSON instead.
2. **Every entry is exercised.** Assert each override actually changes the output
   for its dataset — for a fix, the frame differs from the no-override frame; for
   an `unsupported` entry, the read raises. A stale override is a lie, and this is
   the only way to catch it.
3. **`overrides/` is data-only.** Assert the modules contain no function or class
   definitions — only literal assignments. This is what guarantees the file stays
   readable, and it is a five-line AST check.
4. **No identifier literals outside `overrides/`.** Walk the package AST and fail
   on any string constant matching `^[a-z]{2}\d{4}$` outside `overrides/`. Docstrings
   are exempt by construction, since they are not string *constants* in the
   comparison sense — but that exemption is the loophole, so the check should also
   report how many identifier mentions it found in docstrings, as a number that
   trends down rather than up.

Tests 3 and 4 together are what stop the design from decaying back into a
1,500-line formatter with `if` statements in it. Test 2 is what stops the census
from becoming a graveyard of fixes that no longer apply.

---

## 10. Where the 16 work items land

| # | Work item | Datasets | Mechanism | Why |
|---|---|---|---|---|
| 0 | Sentinel declaration mismatch | 21 | **override** | A fact per dataset (`declared` vs `observed`) |
| 1 | Fixed-width reader | 11 | **code** | A format, shared by all 11 |
| 2 | Telescope index from star catalogue | 1 | **override** | A hand-written mapping; explicitly not a heuristic |
| 3 | Angular unit aliases | 9 | **alias** | Extend `relative_position_scale`; `um0083` is unsupported |
| 4 | `Grinwich` → `Greenwich` | 9 | **alias** | Value alias |
| 5 | Required column null | 10 | **code** | Source gaps; the reader must tolerate them uniformly |
| 6 | Value out of range | 8 | **code** | Range checks belong in `verify()`, not per dataset |
| 7 | Unrecognised coordinate labels | 12 | **alias** | Label aliases |
| 8 | Descriptor omits a column | 3 | **override** | A fact: the explicit column names by position |
| 9 | Local mean time, no meridian | 1 | **override** | `nm0051`: one row, genuinely ambiguous → `unsupported` |
| 10 | Duplicate Format headings | 5 | **override** | A fact: the group sizes, so headings can be suffixed |
| 11 | Relative pair columns not found | 16 | **code** | Finder bug — fix the finder |
| 12 | RA/Dec columns not found | 1 | **override** | A fact: which columns are RA/Dec |
| 13 | Epoch columns not inferrable | 3 | **override** | A fact: which column is the epoch |
| 14 | Format in a foreign layout | 1 | **code** | A dialect |
| 15 | Duplicate key in Informations | 1 | **code** | Parser tolerance, shared |

**Tally: 9 items are code (shared), 7 are overrides (per dataset).** The alias work
is folded into items 3, 4 and 7, which are three of the nine shared items.

The nine shared items break down as three alias gaps, three column-selection bugs,
one file format, and two parser-tolerance issues. That is the argument: a class per
dataset would have put nine shared fixes into per-dataset code and made the corpus
*harder* to reason about, not easier.

---

## 11. Class diagram

```mermaid
classDiagram
    direction TB

    class DatasetOverride {
        +str identifier
        +str note
        +SentinelFix sentinel
        +dict telescope_index
        +dict columns
        +str epoch_column
        +str time_scale
        +dict units
        +str epoch_of_equinox
        +str unsupported
        +is_supported() bool
    }

    class SentinelFix {
        +float declared
        +float observed
    }

    class overrides {
        <<module>>
        +OVERRIDES dict
        +get(identifier) DatasetOverride
        +all() list~DatasetOverride~
    }

    class AliasTable {
        <<module>>
        +information_key(heading) str
        +frame_center(value) FrameCenter
        +time_scale(value) TimeScale
        +angular_unit(phrase) float
        +coordinate_kind(label) CoordinateKind
        +section(heading) str
    }

    overrides o-- DatasetOverride
    DatasetOverride --> SentinelFix
    overrides ..> AliasTable : falls back to
```

---

## 12. Migration

Nothing here requires a rewrite. The order is:

1. **Extract the alias tables** that already exist (`_COORDINATE_LABELS`,
   `SECTION_ALIASES`, `INFORMATION_FIELDS`) into `aliases/`, and extend
   `relative_position_scale` with the missing unit phrases. Mostly a move, no
   behaviour change, and it immediately makes the formatter shorter.
2. **Add `overrides/` with the 21 sentinel entries.** This is the highest-value
   item in the survey and it is pure data — no logic changes at all.
3. **Add the `unsupported` entries** for the 12 unrecoverable identifiers, so they
   fail with a reason instead of a traceback.
4. **Fix the shared bugs** (items 5, 6, 11, and the parser-tolerance items 14, 15)
   in shared code. These are the ones that must *not* become overrides. Item 12 is
   the exception — it is a single dataset, so it is a `columns` override.
5. **Add the per-row coordinate-kind branch** in the formatter when the fixed-width
   reader lands, since `sm0034` needs both.

Steps 1–3 are mechanical and low-risk. Step 4 is the real engineering. Step 5 is
the only new logic.

---

## 13. One thing to be careful about

`conf/datasets/generated/*.yaml` in `orbitdet` is **not** this. Those are
*outputs* — the reader's interpretation of a descriptor, written for Hydra. The
`overrides/` files are *inputs* — human decisions about datasets the reader cannot
interpret on its own.

Keeping that distinction clear matters, because the generated configs are
regenerable and the overrides are not. An override is a judgement call that should
be reviewed like code, and it should never be silently overwritten by a
regeneration.
