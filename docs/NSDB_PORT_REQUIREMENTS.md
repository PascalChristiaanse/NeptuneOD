# NSDB reader for tudatpy — Requirements

Companion documents: [design proposal](./NSDB_PORT_DESIGN.md) · [development plan](./NSDB_PORT_DEVELOPMENT_PLAN.md)

Status: draft for review. No code has been written.

---

## 1. Scope

The module gives tudatpy users access to the IMCCE **Natural Satellites Data Base**
(NSDB) astrometry: discover what exists, download it once, parse it, and hand it
back as a standard observation frame or a Tudat `ObservationCollection`.

In scope:

- catalogue discovery per planet and per satellite category,
- download and local caching of descriptors and data files,
- parsing of the NSDB descriptor (HTML) and data (fixed-width / delimited) formats,
- conversion to a standard frame and to Tudat observation sets,
- per-dataset corrections (overrides) and shared alias tables, both user-extensible.

Out of scope for v1:

- orbit determination, weighting, outlier rejection — those stay in the consumer,
- mutual-event datasets (`jg0050/51/61/62`, `um0134`), which record *when* two
  satellites appear closest and *how close*, not a sky position, and so do not fit
  the RA/Dec observation model,
- hosting a mirror (a later maybe; if it happens it serves parsed records),
- replacing `tudatpy.data.mpc` or `tudatpy.data.sbdb`.

---

## 2. Requirements

Priority: **M** must-have for v1, **S** should-have, **C** could-have.

| ID | Requirement | Priority |
|----|-------------|----------|
| R1 | Usage feels familiar to tudatpy users | M |
| R2 | Per-dataset corrections are declarative and user-extensible | M |
| R3 | Downloads are cached professionally, in an OS-appropriate location | M |
| R4 | Every frame is reproducible | M |
| R5 | The reader fails loudly rather than guessing silently | M |
| R6 | A warm cache means zero network; tests run offline by default | M |
| R7 | Support is declared per planet and per category, not implied | M |
| R8 | The base URL is a parameter, not a constant | S |
| R9 | Concurrent processes cannot corrupt the cache | M |
| R10 | IMCCE/NSDB attribution and dataset references are preserved | M |
| R11 | Memory and runtime stay bounded on the full corpus | S |

### R1 — Usage feels familiar to tudatpy users

**Rationale.** A user who already knows `tudatpy.data.mpc.BatchMPC` should be able
to guess the NSDB API. The module lives at `tudatpy.data.nsdb`, is re-exported from
`tudatpy.data`, and follows the same shape: a stateful batch object, read-only
properties, `filter(...)` returning a narrowed copy, `to_tudat(...)` returning an
`ObservationCollection`, and `summary()` for a human-readable overview.

**Acceptance.** The public surface is documented on a `docs/tudatpy/source/data/nsdb.rst`
page in the same `autosummary`/`autoclass` style as `mpc.rst`; every public callable
has a numpydoc docstring with `Args`/`Returns`/`Raises`; no public name is a
`DictConfig`, a Hydra key, or a bare `dict`.

### R2 — Per-dataset corrections are declarative and user-extensible

**Rationale.** NSDB descriptors are inconsistent: the same field means different
things in different datasets, and a handful of datasets are simply mislabelled
(`nm0081` declares `epoch of equinox: J2015.0` for ICRS-aligned Gaia DR1
coordinates). Today those corrections are hard-coded branches inside one 1,500-line
formatter, so a user who knows better than the heuristic has to fork the module.

**Acceptance.** Two mechanisms, kept separate:

- **Alias tables** map a descriptor string to a concept (`centre of frame` →
  `center_of_frame`, `geoocentre` → geocentric, `mas` → radians). They are plain
  dicts and tuples, keyed on text, and never mention a dataset. Adding an entry is
  a one-line diff and benefits every dataset that uses that string.
- **Overrides** state that one dataset's data contradicts its own descriptor
  (`um0053` declares sentinel `999.9`, the file writes `999.99`). They are one
  frozen dataclass per dataset, in one file per planetary system, keyed on the
  identifier.

A user can add either without touching the reader. Resolution order for overrides
is documented and deterministic (identifier → planet+category → planet → none).
There is no stage/pipeline framework: the read path is four function calls, and a
customisation that needs different control flow is a workflow-engine problem, not a
library one.

### R3 — Downloads are cached professionally

**Rationale.** The NSDB server is fragile and the same datasets are re-read
constantly during development. The prototype's cache is "does `data/raw/{id}/`
exist" — no freshness, no integrity check, no metadata, no concurrency safety, and
it writes into the working directory.

**Acceptance.** The cache lives in the OS cache directory
(`platformdirs.user_cache_dir("tudatpy")/nsdb`), is overridable by
`TUDATPY_NSDB_CACHE`, stores per-entry metadata (URL, SHA-256, size, fetch time,
`ETag`, `Last-Modified`), supports `prefer-cache` / `refresh` / `offline` /
`no-cache` modes, revalidates with a conditional `GET` instead of re-downloading,
and never leaves a partial file visible to a reader.

### R4 — Every frame is reproducible

**Rationale.** An orbit fit is only defensible if you can say which data produced
it. NSDB descriptors change; a dataset read today may not be the dataset read in
six months.

**Acceptance.** Provenance travels **in the frame, as columns** — `data_source`,
`source_set_id`, `observatory_code`, `reference`, `original_equinox`,
`original_reference_frame`, `original_reduction`, `first_unit`, `second_unit`.

This is what the prototype already does and what downstream code actually consumes:
the weighting and outlier-rejection engines key on `source_set_id` +
`observatory_code`, and the precession and aberration steps read the `original_*`
columns. There is no separate provenance object.

The one thing the columns cannot answer is *which bytes* produced the frame. That is
answered by the cache: `entry.json` holds the descriptor and data SHA-256, the base
URL and the fetch timestamp, and `describe()` prints them. No new type is needed.

### R5 — Fail loudly rather than guessing silently

**Rationale.** The existing corpus survey found 93 of 366 datasets failing and
77,159 unread rows, and — worse — at least one *silent* corruption: 21 datasets
declare a sentinel value that does not match the value actually present (`um0053`
declares `999.9`, the file writes `999.99`), so 1,374 "not given" measurements were
being read as real numbers. Silent substitution is the failure mode that ruins a
fit without anyone noticing.

**Acceptance.** Every heuristic is either (a) a declared, named rule that is logged
at `INFO` and recorded in `describe()`, or (b) an error. Nothing may replace a
value, drop a row, or reinterpret a label without recording that it did. Row counts
are reconciled against the descriptor's declared `total_number` and a mismatch
raises.

### R6 — A warm cache means zero network; tests run offline by default

**Rationale.** CI must not depend on a fragile third-party server, and users on
aircraft or clusters must be able to work from a populated cache.

**Acceptance.** With `mode="offline"` no socket is opened; a cache miss raises
`NSDBCacheMissError`. The test suite runs green with `--no-remote-data` (the
existing tudatpy convention) using checked-in fixtures; live tests are marked
`@pytest.mark.remote_data`.

### R7 — Support is declared per planet and per category

**Rationale.** The rollout is per planet and per category, and the categories are
not equally hard: Neptune's main satellites are largely working, its outer
satellites are not, and the fixed-width Saturn datasets are a separate problem
class. Users need to know what they are getting before they build on it.

**Acceptance.** `reader.capabilities()` returns a DataFrame of
`planet × category → supported / partial / unsupported` with the count of datasets
and the blocking issue for each non-supported cell. It is a function returning a
DataFrame, not a class — there is no behaviour to encapsulate. The table is
generated by a validation script, checked in as JSON, and asserted by a test so it
cannot drift from reality.

### R8 — The base URL is a parameter, not a constant

**Rationale.** A mirror serving pre-parsed artefacts is a stated future goal, and
it is also the cheapest insurance against NSDB downtime. But it is a *maybe*, and
building a source abstraction for it now would be speculative.

**Acceptance.** The IMCCE base URL is a constructor argument on `NSDBDownloader`
with the live value as its default. Nothing more. If a mirror is ever hosted it will
serve already-parsed records, which is a branch at the top of the read path rather
than a swap of the downloader — so the abstraction that would have been needed is
not the one that was tempting to build.

Tests point the downloader at a local `http.server` on a random port, which
exercises the real HTTP path rather than a fake source object.

### R9 — Concurrent processes cannot corrupt the cache

**Rationale.** Notebooks, `joblib` workers and CI jobs read the same cache
concurrently. Two processes writing the same file is how caches get corrupted.

**Acceptance.** Writes go to a temporary file in the same directory, are `fsync`ed,
and are moved into place with an atomic `os.replace`. Per-key advisory locks
(`filelock`) serialise writers; readers never observe a partial file. A test spawns
two processes fetching the same dataset and asserts one download and two valid
reads.

### R10 — Attribution and references are preserved

**Rationale.** NSDB is IMCCE's work and the datasets carry individual publication
references. A library that strips them is both rude and unusable in a paper.

**Acceptance.** The module docstring and docs page state the IMCCE/NSDB attribution
and the request that users cite it; `DatasetRecord.reference` and
`DatasetSummary.reference` are exposed verbatim; `summary()` prints them.

### R11 — Memory and runtime stay bounded

**Rationale.** Neptune alone is 134 datasets (5 inner, 118 main, 11 outer); the
full catalogue across the six planets is 760. Materialising everything by default
would be slow and memory-hungry.

**Acceptance.** Reading one dataset is lazy — nothing is fetched until `frame()` or
`to_tudat()` is called. `NSDBCollection` reads datasets one at a time and
concatenates, rather than holding all raw tables. Targets: warm read of one dataset
< 150 ms, full Neptune corpus warm < 20 s, peak RSS < 500 MB.

---

## 3. Non-functional targets

| Metric | Target |
|--------|--------|
| Cold fetch, one dataset (descriptor + data) | < 2 s on a normal link |
| Warm read, one dataset | < 150 ms |
| Warm read, full Neptune corpus (134 datasets) | < 20 s |
| Peak RSS, full Neptune corpus | < 500 MB |
| Network calls, warm cache, `prefer-cache` | 0 |
| Network calls, warm cache, `refresh` | 1 conditional `GET` per artefact |
| Datasets silently losing rows | 0 |

---

## 4. Deliberate non-goals

- **Not a general HTTP client.** No retry framework, no async, no connection
  pooling beyond `requests.Session`.
- **Not a data-quality authority.** Where NSDB is wrong, the module records the
  correction and says so; it does not silently "fix" the archive.
- **Not a replacement for `astroquery`.** NSDB has no `astroquery` module; this is
  a bespoke reader, not a wrapper.
- **No Hydra.** The prototype's `NSDBManager` writes Hydra configs for `orbitdet`.
  That is an `orbitdet` concern and does not belong in tudatpy.
