# NSDB reader for tudatpy — Development plan

Companion documents: [requirements](./NSDB_PORT_REQUIREMENTS.md) · [design proposal](./NSDB_PORT_DESIGN.md)

Status: draft for review. No code has been written.

---

## 1. Shape of the work

Six phases. Each phase ends with something usable and testable, and each has an
exit criterion that is a *test*, not a feeling. Phases 1–3 are the vertical slice
that proves the design; 4–6 are breadth.

```mermaid
flowchart LR
    P1["P1<br/>Cache +<br/>downloader"]
    P2["P2<br/>Parser + formatter<br/>port"]
    P3["P3<br/>Neptune main<br/>(vertical slice)"]
    P4["P4<br/>Neptune inner<br/>+ outer"]
    P5["P5<br/>Saturn, Uranus,<br/>Jupiter"]
    P6["P6<br/>Docs +<br/>release"]

    P1 --> P2 --> P3 --> P4 --> P5 --> P6
```

---

## 2. Phases

### P1 — Cache and downloader

**Why first.** Everything else sits on top of it, and it is the only part with no
dependency on NSDB's messy data. It can be built and tested against a local HTTP
server with zero risk.

**Deliverables**

- `tudatpy/data/nsdb/cache.py` — `NSDBCache`, `CacheEntry`, `CachePolicy`,
  `CacheMode`, `CacheStats`.
- `tudatpy/data/nsdb/downloader.py` — `NSDBDownloader` with conditional `GET` and a
  `base_url` constructor argument.
- `tudatpy/data/nsdb/errors.py` — the exception hierarchy.
- `platformdirs` and `filelock` added to `environment.yaml`.
- A `conftest.py` fixture that serves fixtures from a local `http.server`.

**Exit criteria**

- [ ] Warm cache performs zero network calls (asserted with a request-counting
      stub session).
- [ ] `OFFLINE` on a miss raises `NSDBCacheMissError` without opening a socket.
- [ ] A `304` response updates `fetched_at` and does not rewrite the data file.
- [ ] Two concurrent processes fetching the same dataset produce one download and
      two valid reads.
- [ ] A truncated download leaves no visible entry and raises `NSDBChecksumError`.
- [ ] `TUDATPY_NSDB_CACHE` relocates the cache; `prune()` respects `max_bytes`.

### P2 — Parser and formatter port

**Why second.** The parser is already good; the formatter is where the design
changes. Doing this before any planet-specific work keeps the tier boundaries honest.

**Deliverables**

- `tudatpy/data/nsdb/parser.py` — `NSDBParser`, `DatasetRecord`, `FormatSpec`
  (with `spans`), `Observatory`, `Satellite`, `Observable`.
- `tudatpy/data/nsdb/aliases/` — one module per concept (`information.py`,
  `frame_center.py`, `time_scale.py`, `units.py`, `coordinates.py`, `sections.py`),
  each a table plus a lookup that raises on an unknown value.
- `tudatpy/data/nsdb/overrides/` — `DatasetOverride`, `SentinelFix`, the registry,
  and one file per planetary system.
- `tudatpy/data/nsdb/frame.py` — `StandardFrame`, enums, `NOT_GIVEN`, `verify`.
- `tudatpy/data/nsdb/formatter.py` — `format_frame(record, data, override, entry)`.
- Port the existing parser/formatter tests; add fixed-width and per-row-kind cases.

**Exit criteria**

- [ ] The parser produces byte-identical `DatasetRecord`s to the prototype on all
      83 Neptune descriptors on disk (`data/raw/nm*`).
- [ ] `FormatSpec.spans` reads the three fixed-width dialects (`sm0034` prose byte
      ranges, `sm0020` CDS tables, `sm0039` FORTRAN format).
- [ ] A dataset with per-row `coordinate_kind` (`sm0034`) yields a frame with a
      per-row kind column, not a single dataset-wide kind.
- [ ] Every alias lookup and override application appends a note that
      `describe()` prints.
- [ ] A declared-vs-observed sentinel mismatch raises rather than substituting.

### P3 — Neptune main satellites (vertical slice)

**Why third.** This is the corpus that is already on disk and already largely
working. It is the smallest set that exercises the whole stack end to end.

**Deliverables**

- `tudatpy/data/nsdb/readers/neptune.py` — `NeptuneNSDB`.
- `tudatpy/data/nsdb/readers/base.py` — `NSDBReader`.
- `tudatpy/data/nsdb/dataset.py` — `NSDBDataset`, `NSDBCollection`.
- `tudatpy/data/nsdb/convert.py` — `to_tudat` adapter onto the existing
  `(observation_type, coordinate_kind)` dispatch.
- `tudatpy/data/nsdb/__init__.py` re-exports; `tudatpy/data/__init__.py` entry.
- `docs/tudatpy/source/data/nsdb.rst` + toctree entry in `data.rst`.
- `tests/test_tudatpy/test_data_nsdb.py` with `remote_data` markers.

**Exit criteria**

- [ ] `NeptuneNSDB().dataset("nm0001").to_tudat(bodies)` returns an
      `ObservationCollection` with the expected number of observation sets.
- [ ] All 83 on-disk Neptune datasets read without an unhandled exception; the
      failures are `NSDBUnsupportedDatasetError` with a stated reason. (The live
      catalogue has 118 `nm` datasets; the 35 not on disk are fetched in P4.)
- [ ] `capabilities()` reports `neptune/main` as `supported` for the 83 on-disk
      datasets, and `partial` overall until P4 fetches the remaining 35.
- [ ] The full suite passes with `--no-remote-data`.
- [ ] `summary()` prints identifier, category, count and reference.

### P4 — Neptune inner and outer satellites

**Why fourth.** Same planet, harder categories. This is where the multi-observatory
and telescope-index work lands.

**Deliverables**

- `Category` entries for `mnepoinn` (`ni*`) and `mnepoout` (`no*`).
- Generalised observatory resolution: a declared selector column, not a
  two-dataset special case.
- `no0001` multi-observatory support (per-row observatory/observer/telescope
  indices).
- `capabilities()` generation script + checked-in JSON.

**Exit criteria**

- [ ] `no0001` produces one observation set per observatory.
- [ ] `capabilities()` reports `neptune/inner` and `neptune/outer` with an honest
      status and a blocking issue where applicable.
- [ ] The capability JSON is asserted by a test against a live run.

### P5 — Saturn, Uranus, Jupiter

**Why fifth.** These are where the corpus survey found the real damage: 52,632
unread rows in 11 fixed-width Saturn datasets, the `sm0084` telescope index read
from a star catalogue, and the angular-unit aliases spread across 9 datasets.

**Deliverables**

- `SaturnNSDB`, `UranusNSDB`, `JupiterNSDB`, `MarsNSDB`, `PlutoNSDB` — each is
  ~20 lines of catalogue root plus category list, so there is no reason to defer
  any of them once the base class is stable.
- Per-planet category lists (the only per-planet data).
- Unit aliases added to `relative_position_scale` in `preprocessing/columns.py`.
- `Grinwich → Greenwich` and the other typo corrections as declared rules.

**Exit criteria**

- [ ] The 11 fixed-width datasets (52,632 rows) read, or each remaining one is
      explicitly `unsupported` with a reason. Note that 52,538 of those rows are
      three Saturn datasets (`sm0034/35/36`), so this is a Saturn-shaped problem
      even though the format is general.
- [ ] `sm0084` resolves its telescope index correctly.
- [ ] No dataset silently substitutes a sentinel value.
- [ ] `capabilities()` covers all six planets.

### P6 — Docs and release

**Deliverables**

- A worked example notebook under `docs/tudatpy/source/examples/`.
- Attribution section, citation guidance, changelog entry.
- Deprecation policy note for the `orbitdet` prototype.

**Exit criteria**

- [ ] Docs build clean; every public symbol is on the API page.
- [ ] A user can go from `pip install tudatpy` to a plotted Neptune observation
      set following only the docs page.

---

## 3. Rollout matrix

The order is deliberate: prove the design on the corpus that already works, then
take on the categories with known structural problems, then the other planets.

| Planet | Inner | Main | Outer | Datasets |
|--------|-------|------|-------|----------|
| Neptune | P4 | **P3** | P4 | 134 |
| Saturn | P5 | P5 | P5 | 194 |
| Uranus | P5 | P5 | P5 | 147 |
| Jupiter | P5 | P5 (`gal`) | P5 | 229 |
| Mars | — | P5 | — | 39 |
| Pluto | — | P5 | — | 17 |

`—` means the category does not exist in the NSDB catalogue for that planet.
Counts are from the live category index pages (November 2026) and will drift; the
`capabilities()` JSON is the authority, not this table.

Mutual-event datasets (`jg0050/51/61/62`, `um0134`) are not a category — they are
individual datasets inside the main categories that record event timing rather than
sky position. They are reported `unsupported` with that reason.

---

## 4. Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| NSDB changes its HTML or catalogue layout | Parser breaks silently | Fixtures checked in; a `remote_data` test asserts the live layout still parses; `NSDBParseError` on unknown headings |
| NSDB goes down or rate-limits | Users blocked | Cache + `OFFLINE` mode; a mirror is a later option, not a v1 dependency |
| Fixed-width dialects are more varied than the three known | P5 slips | `FormatSpec.spans` is a data structure, not a parser; a new dialect is a new reader function, not a redesign |
| Scope creep into weighting/outlier rejection | Never ships | Explicit non-goal; `to_tudat` returns a collection and stops |
| `StandardFrame` diverges from `orbitdet`'s schema | Two dialects | Define once in `tudatpy`, have `orbitdet` import it (follow-up) |
| New dependencies rejected by maintainers | P1 blocked | `platformdirs`/`filelock` are small and pure-Python; fallback is `os.environ` + `fcntl`/`msvcrt`, which is worse but possible |

---

## 5. What "done" looks like

A tudatpy user writes:

```python
from tudatpy.data import nsdb

reader = nsdb.NeptuneNSDB()
collection = reader.collection(["nm0001", "nm0002", "nm0003"])
observations = collection.to_tudat(bodies)
```

…and gets an `ObservationCollection` they can hand to an estimator, with a
`summary()` that tells them exactly which files, which override and which alias
entries produced it. No network call on the second run. No silent substitution.
No Hydra.
