# NSDB reader for tudatpy — Design proposal

Companion documents: [requirements](./NSDB_PORT_REQUIREMENTS.md) · [development plan](./NSDB_PORT_DEVELOPMENT_PLAN.md)

Status: draft for review. No code has been written.

---

## 1. What exists today

The prototype in `src/orbitdet/data/` is a five-class pipeline with clean seams and
one weak layer.

| Module | Lines | Role | Verdict |
|--------|-------|------|---------|
| `nsdb_downloader.py` | 308 | Catalogue URLs, `fetch`, `fetch_many`, `fetch_available_datasets` | **Replace the cache**, keep the URL model |
| `nsdb_parser.py` | 1079 | HTML descriptor → `NSDBRecord` | **Keep**, extend |
| `nsdb_formatter.py` | 1524 | `NSDBRecord` + data → standard frame | **Split**, make pluggable |
| `nsdb_manager.py` | 423 | Config/Excel output, Hydra coupling | **Drop** from the port |
| `nsdb_source.py` | 130 | `descriptor_for` / `frame` / `frame_from_config` | **Promote** to the public API |

### 1.1 What is genuinely good and should survive

- **The parser is pure.** `NSDBParser` takes HTML text and returns a frozen
  `NSDBRecord`. No I/O, no globals, no config. That is why it is testable and why it
  ports unchanged.
- **Parse and format are separate.** The descriptor's *declarations* and the data
  file's *contents* are reconciled in one place (`classify_coordinates` consults the
  columns when the label is ambiguous). That is the right seam.
- **Downloads are already atomic.** `_download` streams to `.part` then `replace`.
  The prototype got the hard part right; it just has no metadata around it.
- **The frame contract is explicit.** `preprocessing/schema.py` fixes units
  (radians, TDB seconds since J2000), enumerates `CoordinateKind`, and uses
  `NOT_GIVEN = 9999.0` as the in-frame sentinel. A port that invents its own
  contract would create a second, incompatible dialect. Note the two sentinels are
  different things: `NOT_GIVEN` is *our* in-frame marker, while the descriptor's
  declared sentinel (`999.9 if P is not given`) is NSDB's *file* marker. The
  formatter translates one into the other, and that translation is exactly where
  the `um0053` bug lives.
- **Dispatch is by `(observation_type, coordinate_kind)`.** The registry in
  `observations/registry.py` already handles the four real cases
  (`absolute|ra_dec`, `relative|ra_dec`, `relative|cartesian_xy`,
  `relative|position_angle_separation`) and keeps the old fused NSDB type strings
  as aliases. The port should feed this registry, not duplicate it.

### 1.2 What does not survive contact with the requirements

| Problem | Where | Requirement violated |
|---------|-------|---------------------|
| Cache is "does the folder exist" | `NSDBDownloader.is_available_locally` | R3, R4, R9 |
| Cache writes into the CWD (`data/raw`) | `NSDBDownloader.__init__` | R3 |
| No checksum, no TTL, no revalidation | `_download` | R3, R4 |
| Catalogue discovery scrapes the Apache directory index with `bs4` | `fetch_available_datasets` | R7, R8 |
| One class per planet does not exist; planet is a URL prefix | `CATALOGUES` dict | R7 |
| Category (`inner`/`main`/`outer`) is implicit in the identifier prefix | `nm*`, `no*`, `si*` | R7 |
| Corrections are hard-coded branches (`_GAIA_DR1_EPOCH_MARKER`, `Grinwich`) | `nsdb_formatter.py` | R2, R5 |
| `format_columns: dict[int, str]` cannot express byte spans | `NSDBRecord` | R2 |
| One `coordinate_kind` per dataset; `sm0034` has four per row | `NSDBFormatter.format` | R2 |
| Observatory resolution is a two-dataset special case | `find_observatory_selector_column` | R2, R5 |
| Hydra `DictConfig` in the read path | `nsdb_source.frame_from_config` | R1 |
| No record of which bytes produced a frame | `NSDBDownloader` | R4 (answered by `entry.json`) |

### 1.3 The three structural changes

1. **A real cache component.** `NSDBCache` owns the filesystem, the metadata, the
   locking and the freshness policy. `NSDBDownloader` becomes a thin HTTP client
   that asks the cache whether it needs to do anything.
2. **A pipeline of named stages.** `fetch → parse → read → format → convert` becomes
   five objects with a registry, so a dataset can override one stage without
   touching the other four.
3. **A planet/category hierarchy.** `NSDBReader` holds the shared machinery;
   `NeptuneNSDB`, `SaturnNSDB`, … supply the catalogue root and the category list.
   Categories are *data* (a `Category` value object), not subclasses — there are
   three categories and six planets, and a class per combination would be 18
   near-empty classes. It also matters that the category naming is not uniform
   (Jupiter's main category is `gal`), so a naming convention in the base class
   would be wrong for one planet out of six.

---

## 2. Proposed architecture

### 2.1 Layering

```mermaid
flowchart TB
    R["NSDBReader<br/>+ NeptuneNSDB, SaturnNSDB, …"]
    C["NSDBCollection"]
    D["NSDBDataset"]
    DL["NSDBDownloader"]
    CA["NSDBCache"]
    PA["NSDBParser"]
    FO["NSDBFormatter"]
    OVR["DatasetOverride"]
    REC["DatasetRecord"]
    FR["StandardFrame"]

    R --> C
    R --> D
    C --> D
    D --> DL
    D --> PA
    D --> FO
    D --> OVR
    DL --> CA
    PA --> REC
    FO --> FR
```

Read top to bottom: the reader creates datasets and collections; a dataset owns the
four calls that produce a frame; the downloader owns the cache; the parser and
formatter own the model types they produce.

The rule that keeps this honest: **the reader may import the core; the core may
import the model; the model imports nothing from the package.** The parser and
formatter never see a `Dataset` or a `Reader`, which is what makes them testable
with a string literal.

There is no pipeline layer. The read path is five calls in `NSDBDataset`:

```python
entry    = cache.get_or_fetch(downloader, identifier)    # CacheEntry
record   = parse(entry.descriptor_path)                  # DatasetRecord
data     = read(entry.data_path, record.format)          # DataFrame
override = OVERRIDES.get(identifier)                     # DatasetOverride | None
frame    = format_frame(record, data, override, entry)   # StandardFrame
```

That is the whole thing. An earlier draft of this document proposed a `Pipeline` /
`Stage` / `PipelineContext` / `PipelineRegistry` framework to make the read path
customisable. It was cut: the realistic customisations are an override (data) or
post-processing the returned frame, and neither needs a stage protocol. If a
genuinely different control flow is ever needed, that is a workflow-engine problem
(Snakemake), not a library problem.

### 2.2 Class diagram — public API

```mermaid
classDiagram
    direction TB

    class NSDBReader {
        <<abstract>>
        +str planet
        +Path cache_dir
        +CacheMode mode
        +list_datasets(category=None) list~DatasetSummary~
        +dataset(identifier) NSDBDataset
        +collection(identifiers) NSDBCollection
        +capabilities() DataFrame
        #_catalogue_root() str
        #_categories() list~Category~
    }

    class NeptuneNSDB {
        +str planet = "neptune"
        #_catalogue_root() str
        #_categories() list~Category~
    }
    class SaturnNSDB {
        +str planet = "saturn"
    }
    class UranusNSDB {
        +str planet = "uranus"
    }
    class JupiterNSDB {
        +str planet = "jupiter"
    }
    class MarsNSDB {
        +str planet = "mars"
    }
    class PlutoNSDB {
        +str planet = "pluto"
    }

    class NSDBDataset {
        +str identifier
        +Category category
        +DatasetSummary summary
        +DatasetOverride override
        +frame() DataFrame
        +to_tudat(bodies, **kwargs) ObservationCollection
        +describe() str
    }

    class NSDBCollection {
        +list~NSDBDataset~ datasets
        +frame() DataFrame
        +to_tudat(bodies, **kwargs) ObservationCollection
        +filter(predicate) NSDBCollection
        +summary() str
        +__add__(other) NSDBCollection
    }

    class Category {
        <<dataclass>>
        +str name
        +str page_stem
        +str id_prefix
        +str label
    }

    class DatasetSummary {
        +str identifier
        +Category category
        +str title
        +int n_positions
        +str reference
        +date entry_date
        +str descriptor_url
        +str data_url
    }

    class capabilities {
        <<function>>
        +capabilities() DataFrame
    }

    NSDBReader <.. NeptuneNSDB : implements
    NSDBReader <.. SaturnNSDB : implements
    NSDBReader <.. UranusNSDB : implements
    NSDBReader <.. JupiterNSDB : implements
    NSDBReader <.. MarsNSDB : implements
    NSDBReader <.. PlutoNSDB : implements
    NSDBReader --> NSDBDataset : creates
    NSDBReader --> NSDBCollection : creates
    NSDBReader o-- Category : supplies
    NSDBReader ..> capabilities : calls
    NSDBDataset --> Category
    NSDBDataset --> DatasetSummary
    NSDBCollection o-- NSDBDataset
```

`NSDBReader` is abstract only in the sense that `_catalogue_root` and `_categories`
are unimplemented; everything else is shared. A new planet is ~20 lines.

**The collection API is kept deliberately.** `NSDBCollection` with `filter`,
`__add__`, `frame`, `to_tudat` and `summary` mirrors `tudatpy.data.mpc.BatchMPC`,
which is the closest existing precedent in the library. It is more surface than a
bare `reader.to_tudat([...], bodies)` would need, but it is the shape a tudatpy user
already knows, and that is worth more than the saved lines — especially when
defending the design to a codeowner who will ask "why is this different from
`BatchMPC`?".

**Categories are not uniform across planets.** The NSDB catalogue uses a different
middle segment per planet, and the page titles are unreliable — `mmapomai.html`
(Mars, Phobos/Deimos) is titled `Raw.Obs.Data.Jupiter.Outer.Sats`, and
`mjupogal.html` carries the same title. The category must therefore be derived from
the *page filename*, not from the title text:

| Planet | Inner | Main | Outer |
|--------|-------|------|-------|
| Neptune | `mnepoinn` (`ni`) | `mnepomai` (`nm`) | `mnepoout` (`no`) |
| Saturn | `msapoinn` (`si`) | `msapomai` (`sm`) | `msapoout` (`so`) |
| Uranus | `murpoinn` (`ui`) | `murpomai` (`um`) | `murpoout` (`uo`) |
| Jupiter | `mjupoinn` (`ji`) | `mjupogal` (`jg`) | `mjupoout` (`jo`) |
| Mars | — | `mmapomai` (`mm`) | — |
| Pluto | — | `mplpomai` (`pm`) | — |

Jupiter's main category is `gal` (Galilean), not `mai` — the only planet where the
middle segment differs. That is exactly the kind of detail that should live in the
per-planet subclass as data, which is why `_categories()` returns a mapping rather
than the base class assuming a naming convention.

### 2.3 Class diagram — cache and download

```mermaid
classDiagram
    direction TB

    class NSDBCache {
        +Path root
        +CachePolicy policy
        +get(key) CacheEntry | None
        +put(key, temp_path, meta) CacheEntry
        +invalidate(key) None
        +prune(max_age, max_bytes) int
        +stats() CacheStats
        +lock(key) ContextManager
    }

    class CacheEntry {
        +str key
        +Path descriptor_path
        +Path data_path
        +str sha256
        +int size
        +datetime fetched_at
        +str etag
        +str last_modified
        +bool is_fresh(policy) bool
        +to_json() dict
    }

    class CachePolicy {
        +CacheMode mode
        +timedelta max_age
        +bool verify_checksum
        +int max_bytes
        +from_env() CachePolicy
    }

    class CacheMode {
        <<enumeration>>
        PREFER_CACHE
        REFRESH
        OFFLINE
        NO_CACHE
    }

    class NSDBDownloader {
        +str base_url
        +NSDBCache cache
        +Session session
        +fetch(identifier) CacheEntry
        +fetch_many(identifiers) list~CacheEntry~
        +list_datasets(planet, category) list~DatasetSummary~
        -_conditional_get(url, entry) Response
        -_stream_to_temp(url) Path
    }

    NSDBDownloader --> NSDBCache
    NSDBCache --> CacheEntry
    NSDBCache --> CachePolicy
    CachePolicy --> CacheMode
    CacheEntry --> CacheMode : is_fresh
```

There is no `CatalogueSource` abstraction. `NSDBDownloader` takes a `base_url` and
talks to it. The three-implementation seam (`NSDBLive` / `NSDBMirror` /
`LocalDirectory`) was cut as YAGNI: the mirror is a *maybe*, and if it happens it
will serve **already-parsed** data, which is a different code path from fetching
raw descriptors — not a drop-in replacement for the downloader.

What that costs: tests cannot point the downloader at a local directory. They point
it at a `file://` URL instead, which `requests` does not support, so the test
fixtures use a tiny `http.server` on a random port. That is ~15 lines in
`conftest.py` and it exercises the real HTTP path, which is arguably better than a
fake source object.

**Cache layout.** One directory per identifier, under the OS cache root:

```
$TUDATPY_NSDB_CACHE (default: platformdirs.user_cache_dir("tudatpy")/nsdb)
└── nm0001/
    ├── descriptor.html
    ├── data.txt
    └── entry.json        # CacheEntry: sha256, size, etag, fetched_at, urls
```

**Consistency with what tudatpy already does.** `resource_installer.py` already
caches into `~/.cache/tudatpy_resources` (overridable by
`TUDATPY_RESOURCE_CACHE`) and installs into `~/.tudat/resource` (overridable by
`TUDATPY_RESOURCE_DIR`). That is a *resource installer*, not a general cache API,
and it is not exposed for third-party use — which is why this module needs its own.
But it should not look foreign: same `~/.cache/tudatpy*` root, same
`TUDATPY_*_CACHE` env-var override, same SHA-256 verification, same
`ChecksumMismatchError`-style failure. The difference is that `NSDBCache` is
revalidating (it talks to a live server) rather than one-shot (it fetches a pinned
Zenodo artefact), so it needs `ETag`/`Last-Modified` and a freshness policy that
`resource_installer` does not.

**Why `entry.json` and not a single index file.** A per-entry sidecar means a
corrupt or half-written entry affects one dataset, not the whole cache, and it
survives a user copying a single dataset folder around. The index is rebuilt by
scanning, which is cheap at a few hundred entries.

**Freshness.** `PREFER_CACHE` returns a fresh entry without touching the network;
a stale entry triggers one conditional `GET` per artefact (`If-None-Match` /
`If-Modified-Since`). NSDB is served by nginx and does return `ETag` and
`Last-Modified` (verified: `ETag: "597-625b958b41b0e"`,
`Last-Modified: Wed, 30 Oct 2024 22:37:27 GMT`), so a `304` costs a few hundred
bytes instead of a full download. `REFRESH` skips the conditional and re-downloads.
`OFFLINE` never opens a socket. `NO_CACHE` streams to a temp dir and deletes it.

**Concurrency.** `NSDBCache.lock(key)` is a `filelock.FileLock` on
`<entry>/.lock`. Writers hold it across download-and-replace; readers take it only
to read `entry.json`, then read the data file lock-free (safe because the data file
is only ever replaced atomically).

### 2.4 Class diagram — overrides and alias tables

Two mechanisms, deliberately separate. An **alias table** maps a string from a
descriptor to a concept in our code — it is a dictionary, keyed on text, and it
never mentions a dataset. An **override** states that one dataset's data
contradicts its own descriptor — it is keyed on an identifier and cannot be written
without one.

The test: *can you write the entry without naming a dataset?* If yes, it is an
alias. If no, it is an override.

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

    class DatasetRecord {
        +str identifier
        +dict sections
        +Planet planet
        +list~Satellite~ satellites
        +int total_number
        +list~Observatory~ observatories
        +dict telescope_index
        +list~Observable~ observables
        +dict parameters
        +str reference
        +FormatSpec format
        +to_config() dict
    }

    class FormatSpec {
        +dict~int,str~ columns
        +list~Span~ spans
        +str dialect
        +read(path) DataFrame
    }

    overrides o-- DatasetOverride
    DatasetOverride --> SentinelFix
    DatasetRecord --> FormatSpec
    DatasetRecord ..> AliasTable : resolves keys and values through
    DatasetOverride ..> AliasTable : falls back to
```

**Alias tables** are plain dicts and tuples, one per concept, each with a lookup
function that **raises on an unknown value** rather than guessing:

```python
# aliases/information.py — illustrative, not implemented
INFORMATION_KEYS = {
    "centre of frame": "center_of_frame",   # 82 datasets
    "center of frame": "center_of_frame",   # nm0017
    "reference frame": "reference_frame",
    "epoch of equinox": "epoch_of_equinox",
    ...
}

# aliases/frame_center.py
FRAME_CENTERS = (
    (re.compile(r"topocent"),  FrameCenter.TOPOCENTRIC),
    (re.compile(r"geocent|geoocent"), FrameCenter.GEOCENTRIC),   # nm0077 typo
    (re.compile(r"barycent"),  FrameCenter.BARYCENTRIC),
    (re.compile(r"heliocent"), FrameCenter.HELIOCENTRIC),
    (re.compile(r"spacecraft|space craft|satellite|gaia"), FrameCenter.SPACECRAFT),
)
```

Note that `geoocentre` appears in exactly one dataset and is still an alias: it is a
string→concept mapping, so cardinality is irrelevant. Note also that both
`centre of frame` and `center of frame` map to **one** canonical key, which is what
lets every downstream `.get()` be a plain lookup instead of an `or` chain.

**Overrides** are one frozen dataclass per dataset, in one file per planetary
system:

```python
# overrides/uranus.py — illustrative, not implemented
OVERRIDES = (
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
)
```

**Resolution** is a dict lookup, with one escape hatch:

1. an explicit `override=` passed to `reader.dataset(...)`,
2. `OVERRIDES.get(identifier)`,
3. no override.

There is no per-category or per-planet fallback. Both were empty, and a category
that needs a shared correction can be handled by a loop that writes the entries —
which is more explicit than a resolution rule nobody can see at the call site.

**What may not go in an override.** If the fix would help a second dataset, it is an
alias. If it has to inspect the data to decide, it is a code change in the
formatter. An override is only for a fact that cannot be derived from the descriptor
or the data and applies to exactly one dataset.

### 2.5 Class diagram — model and errors

```mermaid
classDiagram
    direction TB

    class StandardFrame {
        +DataFrame data
        +CoordinateKind coordinate_kind
        +ObservationType observation_type
        +FrameCenter center
        +ReferenceFrame reference_frame
        +TimeScale time_scale
        +verify() None
    }

    class NSDBError {
        <<exception>>
    }
    class NSDBCacheMissError
    class NSDBChecksumError
    class NSDBParseError
    class NSDBFormatError
    class NSDBUnsupportedDatasetError
    class NSDBDownloadError

    NSDBError <|-- NSDBCacheMissError
    NSDBError <|-- NSDBChecksumError
    NSDBError <|-- NSDBParseError
    NSDBError <|-- NSDBFormatError
    NSDBError <|-- NSDBUnsupportedDatasetError
    NSDBError <|-- NSDBDownloadError
```

**There is no `Provenance` type.** Provenance travels in the frame as columns
(`data_source`, `source_set_id`, `observatory_code`, `reference`,
`original_equinox`, `original_reference_frame`, `original_reduction`, `first_unit`,
`second_unit`). That is the prototype's existing design and it works — the weighting
and outlier-rejection engines key on `source_set_id` + `observatory_code`, and the
precession and aberration steps read the `original_*` columns.

The one question the columns cannot answer is *which bytes produced this frame*.
That is answered by the cache: `entry.json` holds the descriptor and data SHA-256,
the base URL and the fetch timestamp, and `describe()` prints them. A separate
object would have duplicated state that already exists on disk.

Read the error arrows as *is-a*: `NSDBCacheMissError` is an `NSDBError`. The
hierarchy exists so a caller can catch `NSDBError` for "anything NSDB went wrong"
and still distinguish a cache miss (retry with network) from a parse failure (the
data is not what we expected) from an unsupported dataset (do not retry, it will
never work).

`NSDBUnsupportedDatasetError` is what `capabilities()` predicts: asking for a
dataset in an `unsupported` cell raises immediately with the blocking issue in the
message, rather than failing halfway through formatting.

### 2.6 Sequence — warm read

```mermaid
sequenceDiagram
    participant U as User
    participant R as NeptuneNSDB
    participant D as NSDBDataset
    participant C as NSDBCache
    participant PA as NSDBParser
    participant FM as NSDBFormatter

    U->>R: dataset("nm0001")
    R->>R: resolve summary from catalogue (cached)
    R-->>U: NSDBDataset
    U->>D: frame()
    D->>C: get("imcce/nm0001")
    C-->>D: CacheEntry (fresh)
    Note over D,C: fresh + PREFER_CACHE → no network
    D->>PA: parse(entry.descriptor_path)
    PA-->>D: DatasetRecord
    D->>D: OVERRIDES.get("nm0001")
    D->>FM: format_frame(record, data, override, entry)
    FM-->>D: StandardFrame
    D-->>U: DataFrame
```

Note that `NSDBDownloader` does not appear: on a warm cache it is never
constructed. That is the property R6 asks for, and it is visible in the diagram.

### 2.7 Sequence — cold read with revalidation

```mermaid
sequenceDiagram
    participant D as NSDBDataset
    participant C as NSDBCache
    participant DL as NSDBDownloader
    participant S as IMCCE

    D->>C: get_or_fetch(downloader, "nm0001")
    C-->>D: CacheEntry (stale)
    C->>C: lock(key)
    C->>DL: fetch(summary)
    DL->>S: GET descriptor (If-None-Match)
    alt 304 Not Modified
        S-->>DL: 304
        DL->>C: touch(entry, fetched_at=now)
    else 200 OK
        S-->>DL: body
        DL->>DL: stream to .part, sha256
        DL->>C: put(key, temp, meta)
        C->>C: os.replace(.part → descriptor.html)
    end
    C->>C: unlock(key)
    C-->>D: CacheEntry
```

---

## 3. Mapping from the prototype

| Prototype | Proposal | Change |
|-----------|----------|--------|
| `NSDBDownloader.CATALOGUES` | `NSDBReader._catalogue_root()` | Per-planet subclass; the `Asteroids`/`abin` entry is dropped from v1 (see below) |
| `NSDBDownloader.fetch_available_datasets` | `NSDBDownloader.list_datasets` | Parse the category pages (`mnepomai.html`, …) for metadata; the directory index only for existence |
| `NSDBDownloader.is_available_locally` | `NSDBCache.get` + `CachePolicy` | Freshness, checksums, metadata |
| `NSDBDownloader._download` | `NSDBDownloader._stream_to_temp` + `NSDBCache.put` | Atomicity kept, metadata added |
| `NSDBParser` | `NSDBParser` | Unchanged internals |
| `NSDBRecord.format_columns` | `FormatSpec.columns` + `FormatSpec.spans` | Byte spans for the 11 fixed-width datasets |
| `NSDBFormatter.format` | `format_frame(record, data, override, entry)` | Hard-coded branches become alias entries or overrides |
| `NSDBFormatter.resolve_epoch_of_equinox` | `DatasetOverride.epoch_of_equinox` | Same behaviour, now visible in a file |
| `NSDBFormatter.classify_coordinates` | `aliases/coordinates.py` + per-row `coordinate_kind` | Handles `sm0034`'s four modes |
| `NSDBFormatter.resolve_observatory_codes` | `DatasetOverride.telescope_index` | Generalised from two datasets |
| `NSDBParser.INFORMATION_FIELDS` | `aliases/information.py` | One canonical key per concept, no `or` chains |
| `NSDBFormatter._FRAME_CENTER_LABELS` | `aliases/frame_center.py` | Adds `geoocentre`, `Gaia` |
| `NSDBManager` | — | Not ported (Hydra/Excel is `orbitdet`'s job) |
| `NSDBSource.frame_from_config` | `NSDBDataset.frame()` | No `DictConfig` in the public API |
| `preprocessing/schema.py` | `StandardFrame` | Same contract, tudatpy-native |

### 3.1 Why the asteroid catalogue is out of scope

`CATALOGUES` includes `"Asteroids": ".../abin/"`, and the datasets are real
(`abin0001` is a TNO binary with `X, Y (secondary relative to primary)`). But the
descriptor has no `planet:` field — it has `asteroid: 2003 QY90` and
`satellites: companion` — so `parse_planet` returns `None` and the whole
planet/category model does not apply. Supporting it would mean a seventh reader
whose "planet" is a per-dataset asteroid designation, which is a different
abstraction, not a subclass.

It is a good v2 candidate precisely because the descriptor format is otherwise
identical. Dropping it from v1 keeps `NSDBReader` honest: every subclass really is
a planetary system.

### 3.2 The `StandardFrame` question

`orbitdet`'s `preprocessing/schema.py` is a good contract but it is `orbitdet`'s.
Two options:

- **(a) Reimplement the contract in `tudatpy.data.nsdb`** — a small dataclass with
  the same units, enums and `NOT_GIVEN` sentinel. No dependency, no coupling, but
  two definitions to keep in sync.
- **(b) Depend on `orbitdet`** — unacceptable; `tudatpy` cannot depend on a
  downstream library.

**Recommendation: (a), with the enums defined once in `tudatpy.data.nsdb` and
`orbitdet` importing them from `tudatpy` afterwards.** That inverts the dependency
correctly and leaves one definition. It is a follow-up, not a v1 blocker.

### 3.3 What a per-planet subclass actually contains

The base class carries the machinery; a planet supplies three things and nothing
else. Illustrative shape, not implemented:

```python
class NeptuneNSDB(NSDBReader):
    planet = "neptune"

    def _catalogue_root(self) -> str:
        return "https://nsdb.imcce.fr/obspos/OBS_COLL/N/"

    def _categories(self) -> list[Category]:
        return [
            Category("inner", "mnepoinn", "ni", "Neptune inner satellites"),
            Category("main",  "mnepomai", "nm", "Neptune main satellites"),
            Category("outer", "mnepoout", "no", "Neptune outer satellites"),
        ]

```

That is the whole contract — two methods, both returning data. Saturn adds the
fixed-width dialect hints; Jupiter maps its main category to `gal` instead of `mai`.
Neither overrides a *method*.

Note what is **not** here: the `Grinwich` typo and the `mas` unit are not per-planet
data, they are alias-table entries, so they live in `aliases/` and every planet gets
them for free. A planet subclass only carries what is genuinely planet-specific.

### 3.4 The mirror, if it happens

The mirror is a *maybe*, and it is out of scope for v1. It is worth one paragraph
here only because it constrains one decision: **do not build a source abstraction
now.**

If a mirror is ever hosted, it will serve **already-parsed** data — that is the
whole point, since parsing is the hard part and the raw descriptors are already
public. That means a mirror client is not a drop-in replacement for the downloader;
it is a different code path that skips `NSDBParser` entirely:

```python
# hypothetical, not planned
if mirror_url:
    record = DatasetRecord.from_json(fetch(mirror_url + f"/{identifier}.json"))
else:
    record = parse(fetch(imcce_url + f"/{identifier}.html"))
```

One `if` at the top of the read path. That is why `CatalogueSource` was cut: the
abstraction would have been built for a swap that turns out to be a branch.

The one thing worth deciding now is the **artefact format**, because it is a public
contract the moment anyone else consumes it:

```json
{
  "format": 1,
  "generated": "2026-11-27T00:00:00Z",
  "upstream": "https://nsdb.imcce.fr/obspos/OBS_COLL/",
  "identifier": "nm0001",
  "descriptor_sha256": "…",
  "data_sha256": "…",
  "record": { "...": "the DatasetRecord, serialised" }
}
```

Three properties matter:

- **`format: 1` is versioned from day one.** The client refuses a format it does
  not know rather than guessing.
- **The upstream hashes travel with the record.** A consumer can tell which raw
  files produced this parse, which is what makes the mirror auditable.
- **The record is the whole artefact.** No separate manifest, no per-dataset
  directory tree — one JSON file per dataset, named by identifier. A manifest is
  only needed if you want to enumerate without listing, and a directory listing
  does that.

This is deliberately *not* designed in detail. It is recorded so that when the
mirror is built, the format is a small extension rather than a redesign.

---

## 4. Open decisions

| # | Decision | Recommendation |
|---|----------|----------------|
| 1 | `platformdirs` and `filelock` as new dependencies | Yes — both are small, pure-Python, conda-forge available, and hand-rolling either is worse |
| 2 | `pyparsing` for the descriptor key/value block | Replace with a regex; the grammar is one line and `pyparsing` is not currently a tudatpy dependency |
| 3 | `bs4` for catalogue pages | **Drop.** The category pages are `<PRE>` fixed-width text with zero `<table>` elements (verified), so `bs4` buys nothing over a regex on the `<A HREF>` links. The directory index does have one table, but its rows are just filenames. Removing `bs4` also removes a dependency that `mission_data_downloader` imports but `environment.yaml` never declares |
| 4 | Mirror in v1 | No. No source abstraction either — a mirror would serve parsed data, which is a branch, not a swap |
| 5 | Mutual-event datasets | Out of scope; `capabilities()` reports them `unsupported` |
| 6 | Where `StandardFrame` lives | `tudatpy.data.nsdb`, `orbitdet` imports it later |
| 7 | Default `max_age` | 30 days for data, 7 days for descriptors (descriptors change more often) |
| 8 | Asteroid catalogue (`abin`) | Out of scope for v1; the descriptor has no `planet:` field, so it does not fit the planet/category model |
| 9 | Mirror artefact format | One versioned JSON per dataset, carrying the upstream hashes. Recorded in §3.4, not built |
