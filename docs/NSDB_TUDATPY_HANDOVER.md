# NSDB reader in tudatpy — handover

Status as of 2026-12-15. Self-contained: what exists, how to run it, what is
broken, and what to do next.

Companion documents (design, written before implementation):
[requirements](./NSDB_PORT_REQUIREMENTS.md) ·
[design](./NSDB_PORT_DESIGN.md) ·
[development plan](./NSDB_PORT_DEVELOPMENT_PLAN.md) ·
[edge cases](./NSDB_EDGE_CASE_DESIGN.md)

---

## 1. Where the code is

The port lives in **tudatpy**, not in this repository:

```
/home/pascal/Documents/tudatpy
  branch   feature/nsdb-reader
  remote   https://github.com/PascalChristiaanse/tudat_UTAS.git
  module   src/tudatpy/data_input/data_retrieval/nsdb/
```

~9,200 lines of Python. Layout:

| Path | Role |
|---|---|
| `cache.py` | `NSDBCache`, `CacheEntry`, `CachePolicy` — XDG-style on-disk cache |
| `downloader.py` | `NSDBDownloader`, category-page scraping, row layouts |
| `parser.py` | `DatasetRecord` — descriptor text → columns, satellites, references |
| `formatter.py` | **the intricate one.** Raw file → `StandardFrame` |
| `frame.py` | `StandardFrame` dataclass |
| `dataset.py` | `NSDBDataset`, `NSDBCollection` — the user-facing API |
| `summary.py` | `describe()` |
| `tudat.py` | `to_observation_collection()` — **stale, see §7** |
| `systems/` | `NeptuneNSDB`, `UranusNSDB`, `PlutoNSDB`, `MarsNSDB`, `SaturnNSDB` |
| `corrections/aliases/` | text → enum tables (`COORDINATE_LABELS`, `SATELLITE_NAMES`, …) |
| `corrections/overrides/` | `DatasetOverride` — the per-dataset escape hatch |
| `corrections/preprocessing/` | precession, time scales, frames, aberration, gnomonic |
| `corrections/systems/` | **one module per planetary system** — the per-dataset overrides |
| `corrections/observer.py` | aberration, applied above the formatter (needs an ephemeris) |

The per-system override modules are the answer to "where do I look when one
dataset behaves differently": `corrections/systems/saturn/saturn.py` is 316
lines and holds every Saturn quirk, each with a `note` explaining it.

---

## 2. Build and run

```bash
# build (must activate the env or CMake picks the system toolchain and fails on Boost)
source /home/pascal/miniconda3/etc/profile.d/conda.sh
conda activate tudatpy-dev
cd /home/pascal/Documents/tudatpy && python build.py -j4

# run
PYTHONPATH=/home/pascal/Documents/tudatpy/build/src python ...
```

**The build tree copies Python files.** After editing `src/`, you must:

```bash
cp -r src/tudatpy/data_input/data_retrieval/nsdb build/src/tudatpy/data_input/data_retrieval/
find build/src -name "__pycache__" -type d -exec rm -rf {} +
```

A stale `build/src` copy has already produced one phantom bug (a "12-hour epoch
shift" that did not exist). **Always verify the two trees agree before trusting
a probe result.**

### The prefit-residual harness

`examples/prefit_residuals_nsdb.py` (~800 lines, **gitignored**) reads every
dataset in a category, builds observation collections, and computes residuals
against a SPICE kernel. Any reader defect shows up as an anomalous residual.
This is the primary vehicle for finding bugs.

```bash
python examples/prefit_residuals_nsdb.py \
  --planet saturn --category main \
  --kernel /home/pascal/Documents/NeptuneOD/data/kernels/sat441.bsp \
  --cache /tmp/nsdb_cache \
  --statistics /tmp/reg_saturn_main.txt \
  --output /tmp/reg_saturn_main
```

`--output` is a **stem**; the script appends the satellite slug.

| planet | category | kernel |
|---|---|---|
| neptune | main | `nep098_part-1.bsp` |
| uranus | main | `ura184_part-3.bsp` |
| uranus | outer | `ura184_part-3.bsp` |
| pluto | main | `plu060.bsp` |
| mars | main | `mar099.bsp` |
| saturn | main | `sat441.bsp` |

`.vscode/launch.json` has a target for each (also gitignored).

### Environment gotchas

- `/tmp/nsdb_cache` gets wiped periodically — drop `--offline` to refetch.
- `NSDBCache.put` uses `os.replace` from `/tmp`, which fails cross-device. Use
  `--cache /tmp/nsdb_cache` until that is fixed.
- IERS EOP: a local workaround file is installed at
  `~/.tudat/resource/earth_orientation/eopc01_polar_motion_1846-1961.txt`.
- `spice.get_body_cartesian_state_at_epoch` needs **string** body names
  (`"606"`, `"399"`); `"SAT_601"` is not recognised.
- `spice.convert_ephemeris_time_to_julian_date` takes a scalar, not an array.
- `spice.convert_date_string_to_ephemeris_time` needs `naif0012.tls` loaded.
- `sat459.bsp` carries **only Saturn**, no satellites — every series is skipped.
  Use `sat441.bsp` (661 MB).
- **The Saturnian inner moons need two kernels.** `sat441.bsp` carries Mimas
  through Phoebe plus Helene, Telesto, Calypso, Methone and Polydeuces, but
  **not** Janus, Epimetheus, Atlas, Prometheus, Pandora or Pan. Those six are in
  `sat415.bsp` (624 MB), which in turn carries none of the classical moons. Load
  both. Neither is in `a_old_versions/`: `sat415.bsp` sits in the main
  `spk/satellites/` directory.
- **The inner moons have no name in the toolkit.** `sat415.bsp` carries them by
  NAIF ID only (610, 611, 615, 616, 617, 618), and SPICE's built-in name table
  stops at the nine classical satellites, so `"Janus"` resolves to nothing.
  `data/spice/saturn_satellites.tf` supplies the mapping.
- **Gaia is NAIF `-123`, relative to Earth.** `gaia_flp.bsp` carries it, but
  only from 2013 onward and only relative to Earth, so `de440.bsp` is needed for
  the SSB chain. The frame kernel names it and gives it a 5 m radius, which
  Tudat's default body settings require.
- **`_has_ephemeris` must probe several epochs.** A spacecraft kernel covers
  only its mission; asking for Gaia at J2000 reports it absent when it is
  present.
- **Cassini is not available.** The merged `180927AP_RE_90165_18018.bsp` carries
  the Saturnian satellites but no segment for NAIF `-82` relative to anything
  but itself, so the Cassini-centred datasets cannot be modelled.
- **The outer moons need three kernels.** `sat441.bsp` has Phoebe;
  `sat456.bsp` has the named irregulars (619-631, 636-666); `sat457.bsp` has the
  2004-2007 provisional designations (65067-65154). None of the three overlaps
  the others' bodies, so all three are needed.
- **22 outer designations are in no kernel at all.** `S/2004 S 8`-`S/2004 S 38`
  (most of them), `S/2006 S 4`, `S/2006 S 6` and `S/2007 S 1` appear in the
  descriptors but in no published SPK. The datasets that observe them cannot be
  modelled; 8 of the 92 outer datasets are in this position.
- **The outer moons have no radii in any PCK.** `pck00011.tpc` stops at the
  inner moons and the ring shepherds. `saturn_satellites.tf` supplies nominal
  values, which is all the observation geometry needs: a radius enters only
  through the body's own size, below a milliarcsecond at Saturn's distance.

---

## 3. Current state

| category | RA/Dec | dRA/dDec | PA | sep |
|---|---|---|---|---|
| Neptune main | 0.1823″ | 0.8839″ | 1.2917° | 0.3517″ |
| Uranus main | 0.1847″ | 0.5857″ | 2.1713° | 0.5672″ |
| Uranus outer | 0.3760″ | — | — | — |
| Pluto main | 0.3903″ | 0.0361″ | 0.6400° | 0.0121″ |
| Mars main | 0.3508″ | 1.1766″ | 87.2016° | 19.9469″ |
| Saturn main | 0.5504″ | 0.9410″ | 0.6937° | 22.3144″ |
| Saturn inner | — | 0.8238″ | — | — |
| Saturn outer | 0.2885″ | — | — | — |
| Jupiter galilean | 0.0435″ | 0.1150″ | — | — |

Saturn main: 81,301 observations in 1,083 series, 78 of 81 datasets read.
Saturn inner: 1,020 observations in 13 of 17 datasets; 4 are one-dimensional
observables and are marked unsupported (§7).
Saturn outer: 13,121 observations in 84 of 92 datasets. The 8 that do not read
are 6 Cassini-centred (no trajectory kernel) and 2 topocentric at a station the
MPC catalogue lacks (§7).

Jupiter galilean: 21,058 RA/Dec and 11,256 dRA/dDec observations in 33 of 37
datasets. The 4 that do not read are `jg0001` (17 sites, no per-row observatory
code) and `jg0053`/`jg0069`/`jg0073` (spacecraft-centred, no trajectory kernel).
`jg0014` is marked unsupported: it records the separation between two mutually
eclipsing satellites, not a position (§7). The Galilean figure is the best in
the corpus, because the category is dominated by modern CCD series.

Saturn's PA is now solved (20.18° → 0.69°). Its RA/Dec figure *rose* from
0.4637″ to 0.6322″ because `sm0034`'s 172 absolute series were previously
misclassified as differential and counted under dRA/dDec (median rms 4,136″);
they now land in RA/Dec at 1.64″. Excluding `sm0034`/`sm0035`, Saturn RA/Dec is
unchanged at 0.2715″. The apparent/true-of-date fix (§6 item 28) then took it to
0.5869″, and the satellite-index fixes (§6 item 29) took it to 0.5504″.
Saturn's remaining separation figure is `sm0069` alone —
nineteenth-century micrometric measurements with ~20% relative error, not a
reader defect (§7).

Saturn inner's dRA/dDec is dominated by `si0003`'s Calypso–Tethys series, which
is 9″ out against the ephemeris while the same file's Calypso–Rhea series is
1.3″ (§7). The Gaia datasets are the best in the category: `si0008` reads at
0.156″ in RA and 0.056″ in Dec over 594 positions.

Mars's RA/Dec figure rose from 0.2032″ to 0.3508″ for the same kind of reason:
`mm0019`'s 732 Mars rows now get their own series instead of being attributed to
Phobos, and those two series (0.83″ and 0.65″) enter the median. Excluding
`mm0019`, Mars RA/Dec is 0.1713″.

Mars's PA/separation figures are still poor — see §7.

### Commits on `feature/nsdb-reader`

```
1fe5604  Read the Jovian Galilean satellite category
33a0d69  Read the Saturnian outer satellites' designations and epochs
766d7fc  Read a CDS table's units, and drop rows that are not observations
d216cf1  Read a satellite index the descriptor writes as a designation
06abe1d  Read an apparent of-date direction as true of date
91ee133  Read the Strugnell catalogue's civil dates and seconds-of-time offsets
9838529  Read the ET-UTC column as a correction, not a time of day
26e459d  Read Titan's absolute positions as absolute, and its split angles
5367ebe  Read the Saturnian main satellite category
eb44dad  Read the Martian satellite category
6faa7ca  Read a spacecraft observatory by name, and split a joined observatory list
1eaf696  Read pm0010's X/Y as magnitudes, not signed offsets
6997787  Read the Plutonian satellite category
8adc5db  Remove uo0018's spurious clock offset
```

---

## 4. FIXED: `sm0035` station 136 is written in the equinox of date

**Fixed.** Kept as the worked example of how an equinox defect is told apart
from a station-position defect. The fix is `row_equinoxes_by_column` +
`row_equinoxes_by` on `DatasetOverride`, applied to `sm0034` and `sm0035`
(Option A below). Station 136's RA residual went from **+1,394″ to −0.8″**
(rms 1,293″ → 85″) on both datasets.

### Symptom

`sm0035` c0 n=144: mean **+1,226″** in RA, rms 1,310″; c1 mean **−508″**, rms
543″. The rows are 1977-12-09 onwards, station 136 (Engelhardt Observatory,
Kasan).

### Evidence

1. **The offset is the same for all eight satellites** at that station
   (Mimas +1,197/−493, Enceladus +1,232/−481, Tethys +1,162/−489, Dione
   +1,156/−499, Rhea +1,165/−504, Titan +1,348/−495, Hyperion +1,150/−456,
   Iapetus +1,570/−498). That rules out a per-satellite measurement error.

2. **The offset grows at the precession rate.** Slope test on the 144 Titan
   rows: `dra` = **−167.29 arcsec/yr**, `ddec` = **+52.73 arcsec/yr**. A
   station-position error would be *constant*; an offset growing at the
   precession rate is an **equinox** error. (An earlier conclusion that this was
   a station-coordinate defect was wrong for exactly this reason.)

3. **The equinox-hypothesis test collapses the bias.** Precess the *true* Titan
   position to each candidate equinox and compare to the file value:

   | hypothesis | med dra | med ddec | rms dra | rms ddec |
   |---|---|---|---|---|
   | file value is B1950 | +1378.9″ | −600.1″ | 1282.8″ | 536.9″ |
   | file value is J2000 | −925.1″ | +392.9″ | 1216.0″ | 486.9″ |
   | **file value is of-date** | **−9.9″** | **+2.6″** | 536.0″ | 209.5″ |

4. **The scope is per reference code, not per station.** All 537 station-136
   absolute rows carry equinox code `0` (nominally B1950), but only four of the
   five reference codes are actually of-date:

   | ref | n | years | B1950 hypothesis | of-date hypothesis | truth |
   |---|---|---|---|---|---|
   | 38 (Chugunov 1981) | 129 | 1977–1978 | 1323.2″ | **1.7″** | of-date |
   | 41 (Chugunov & Nefed'ev 1980) | 27 | 1978 | 1332.0″ | **0.8″** | of-date |
   | 45 (Kitkin & Chugunov 1980) | 202 | 1980 | 1382.8″ | **9.7″** | of-date |
   | 51 (Kitkin & Chugunov 1982) | 102 | 1981 | 1426.6″ | **13.0″** | of-date |
   | 56 (Kitkin 1985) | 77 | 1982–1983 | **14.6″** | 1513.3″ | B1950 |

   So the file's equinox code is simply wrong for refs 38/41/45/51. Ref 56 is
   correct. **A blanket `row_equinoxes={"0": "date"}` would break ref 56.**

5. **Simulated fix** (refs 38/41/45/51 → of-date, ref 56 → B1950), station 136,
   all eight satellites:

   | satellite | n | med dra | med ddec | rms dra | rms ddec |
   |---|---|---|---|---|---|
   | Dione | 99 | −9.7″ | +2.4″ | 10.7″ | 5.3″ |
   | Enceladus | 11 | −11.5″ | +2.3″ | 12.3″ | 3.5″ |
   | Hyperion | 10 | +2.9″ | −6.6″ | 15.7″ | 10.4″ |
   | Iapetus | 93 | −11.6″ | +2.4″ | 22.5″ | 39.8″ |
   | Rhea | 118 | −9.7″ | +2.3″ | 95.0″ | 19.8″ |
   | Tethys | 62 | −10.7″ | +2.1″ | 123.1″ | 5.9″ |
   | **Titan** | **144** | **−9.9″** | **+2.6″** | **109.8″** | **18.4″** |

   Titan goes from +1,226″/1,310″ to −9.9″/109.8″. The residual −10″ RA bias is
   common to all eight satellites and is the probe's missing light-time and
   aberration, not the reader.

### The fix (implemented — Option A)

`DatasetOverride` gained `row_equinoxes_by_column` + `row_equinoxes_by`: a
second per-row key column and its own code map, consulted before the equinox
code. The second map wins where it has an entry, and the equinox code decides
the rest.

```python
row_equinox_column="epoch of equinox",
row_equinoxes={"0": "b1950", "1": "date", "2": "j2000"},
row_equinoxes_by_column="reference code",
row_equinoxes_by={"38": "date", "41": "date", "45": "date", "51": "date"},
```

The resolution lives in a new `_row_equinoxes(data, override)` helper in
`formatter.py`, which both `format_frame` (for `original_equinox`) and
`_precess_rows_to_j2000` now call. `_precess_rows_to_j2000` takes the override
rather than a column name and a code map.

**Option A was the right shape** — "the file's own code is untrustworthy, use a
different column" is a general NSDB pattern, not a Saturn one-off.

### Also required (all done)

- **`sm0034` inherits the same 537 rows** (it is the union of `sm0035` and
  `sm0036` per the catalogue page's own comment). Verified: `sm0034` has exactly
  537 station-136 rows, all equinox code `0`, references 45 (202), 38 (129),
  51 (102), 56 (77), 41 (27). `sm0036` has **zero** station-136 rows.
- **The `sm0035` note** was rewritten: the rows carry equinox code `0`
  (nominally B1950) but references 38, 41, 45 and 51 are written in the mean
  equinox of date, which is why the offset is identical for all eight
  satellites and grows at the precession rate.
- **`parse_equinox` accepts `"date"`** — confirmed, returns
  `EquinoxSystem.OF_DATE`.
- **`_precess_rows_to_j2000` still swallows `ValueError`/`KeyError`** and
  silently skips the precession. A bad label fails quietly. Still worth logging.

### A second bug this exposed

`sm0034`'s `coordinates` label is a **code list** naming all four of its row
types — `"0 - absolute (alpha, delta), 1 - X, Y, 2 - differential (Delta alpha,
Delta delta), 3 - position angle, separation"`. The `is_differential` test sees
the word "differential" and marks the whole frame relative, so the type-0
absolute rows were never precessed to J2000 at all. `row_type_absolute` was
already applied, but only *after* `format_frame` had run, which is too late.

Fixed by giving `DatasetOverride` an `observation_type` field and setting it per
row-type code inside `_format_by_row_type`'s `kind_override`. Before the fix
`sm0034`'s absolute rows sat in the dRA/dDec panel at a median rms of 4,136″;
after, they sit in RA/Dec at 1.64″.

### Verification

| dataset | before | after |
|---|---|---|
| `sm0035` station 136, RA | +1,394″ (rms 1,293″) | **−0.8″ (rms 85″)** |
| `sm0034` station 136, RA | +1,394″ (rms 1,293″) | **−0.8″ (rms 85″)** |
| `sm0034` absolute rows | dRA/dDec, rms 4,136″ | RA/Dec, rms 1.64″ |
| Saturn main PA | 20.1831° | **0.7011°** |
| Saturn main dRA/dDec | 1.2726″ | **0.9970″** |
| Saturn main RA/Dec | 0.4637″ | 0.6322″ (see §3) |
| Saturn main sep | 22.3144″ | 22.3144″ |

Neptune, Uranus, Pluto and Mars reproduce their §3 baselines exactly.

---

## 5. Architecture decisions (all user-driven cuts — do not re-litigate)

- **No pipeline/stage framework.** The read path is five calls in
  `NSDBDataset.frame()`.
- **No `CatalogueSource`.** `NSDBDownloader` takes `base_url`.
- **No `Provenance` type.** Provenance is nine DataFrame columns.
- **Alias vs override.** Alias = keyed on text, never names a dataset. Override
  = keyed on identifier. Test: *can you write the entry without naming a
  dataset?*
- **Corrections are the library's job by default**, overridable per dataset.
- **No statistical outlier rejection.** Explicitly rejected by the user.
- **Aberration lives above the formatter** (`corrections/observer.py`) because
  it needs an ephemeris.

### `DatasetOverride` fields

`identifier`, `note`, `sentinel`, `telescope_index`, `columns`,
`coordinate_kind`, `unsigned_offsets`, `epoch_column`, `epoch_offset_days`,
`time_scale`, `civil_day`, `units`, `epoch_of_equinox`, `aberration`,
`satellites`, `sexagesimal`, `position_angle_reversed`, `position_angle_offset`,
`position_angle_offset_column`, `position_angle_offsets`, `presence_columns`,
`swap_values`, `row_body_column`, `row_body_pairs`, `row_equinox_column`,
`row_equinoxes`, `row_equinoxes_by_column`, `row_equinoxes_by`,
`row_center_column`, `row_center_centers`, `row_type_column`, `row_type_kinds`,
`row_type_absolute`, `observation_type`, `row_unit_column`, `row_units`,
`row_angle_units`, `row_first_units`, `drop_rows`, `drop_impossible_dates`,
`row_scale_column`, `row_scale_unit`, `time_scale_offset_hours`, `unsupported`.

The fields added while fixing Saturn:

| field | what it says |
|---|---|
| `civil_day` | The source dates its rows by the civil day, so do not add the +12 h astronomical-day shift to pre-1925 epochs. |
| `row_first_units` | The unit of the *first* value column per row-type code, when the two columns of one row take different units and the first is not the position angle. |
| `row_equinoxes_by_column` / `row_equinoxes_by` | A second per-row key column and its code map, consulted before `row_equinox_column`, for files whose own equinox code is wrong for some rows. |
| `observation_type` | Absolute or relative, when the descriptor's label is a code list that cannot say. Applied per row-type code. |
| `drop_rows` | A column and the value prefixes that mark rows which are not observations of a body. `si0003`'s plate-centre rows (`C*`, `C5`, `C3`) are the astrometric solution, not a satellite. |
| `drop_impossible_dates` | Drop the rows whose day exceeds the month's length. Per row, because day 31 is legitimate in seven other months of the same file. |
| `row_scale_column` / `row_scale_unit` | A column holding a per-row scale factor and the unit it is in. `jg0001` measures micrometres against a plate whose scale is 20–206 arcsec/mm, stated on every row. |
| `time_scale_offset_hours` | Hours to add to the recorded time to reach the named scale, when the descriptor writes a local offset into the scale's name (`jg0010`'s `UTC-3h`). |

> **Note:** the two duplicated field definitions (`row_angle_units`,
> `row_equinoxes`) have been removed.

### `StandardFrame`

Fields: `data`, `observation_type`, `coordinate_kind`, `frame_center`,
`reference_frame`, `time_scale`, `satellite`, `reference_body`,
`position_angle_reversed`, `unsigned_offsets`.

`data` columns: `epoch_tdb`, `first_value`, `second_value`, `data_source`,
`source_set_id`, `observatory_code`, `reference`, `original_equinox`,
`original_reference_frame`, `original_reduction`, `first_unit`, `second_unit`,
`satellite`, `reference_satellite`. A mixed-kind dataset also gets
`coordinate_kind` and possibly `observation_type` and `frame_center`.

---

## 6. Bugs already found and fixed (do not re-chase)

1. Saturn's page has **eight** count columns `S1`–`S8`, `-` for N/A, and a
   receptor suffix in the type column (`phot rel/S`, `CCD  rel/S5`).
2. `MZ` (Moscow zone time, UTC+3) was an unrecognised timescale.
3. CDS byte-by-byte tables (`Bytes Format Units Label`) were not parsed.
4. A one-byte field written `Column 35.` with no range.
5. **Byte spans are 1-based inclusive; `read_fwf` is 0-based exclusive.** Every
   fixed-width dataset was off by one byte (`1966` read as `966`).
6. The `columns` rename ran only in the whitespace path, not the fixed-width
   early return.
7. `_find_xy` did not accept `X=Delta(alpha)*cos(delta)`.
8. **The Strugnell-Taylor `coordinates` label is a code list** containing the
   word "differential" in its legend, so every absolute row was marked relative.
   An absolute position modelled as an offset is ~171° out — the π-to-−π wrap.
9. A PA in **degrees** beside a separation in **arcseconds**, in the same two
   columns.
10. `sm0069` splits its separation into minutes and seconds, each with its own
    sentinel, never composed.
11. `_sexagesimal` did not mask per-part sentinels.
12. `sm0033` writes `-99.0` for a missing RA where the descriptor says blank.
13. `sm0010` records the equinox per row (`0`=J2000, `5`=B1950).
14. `sm0058` records equinox and centre per row.
15. `sm0065`'s descriptor lists no satellites at all.
16. `sm0041`/`sm0045` declare X/Y but the value columns are `ObsRA`/`ObsDE` and
    `Obs1`/`Obs2`.
17. `Hiperion` misspelling.
18. The plate-centre codes `C5`/`C6`/`C*` are not physical bodies.
19. `sat459.bsp` carries only Saturn, no satellites.
20. `original_equinox` carried the descriptor's raw code list instead of the
    per-row equinox.
21. **`_epoch_layout` picked the `ET-UTC` correction column as the
    seconds-of-time component.** Fixed with `_TIME_CORRECTION_WORDS`. This
    improved Mars dRA/dDec 2.025″ → 1.177″ and Saturn 2.156″ → 1.273″.
22. **`_epoch_layout` picked the opposition *index* as the calendar year.**
    `_component(columns, "year")` matched `"Opposition year code number (1=1874
    to 122=1999)"`, dating `sm0020` and `sm0045` to years 105–122. Fixed with
    `exclude=("opposition", "code")`.
23. **`sm0020`'s `coordinates: relatives` label was not recognised as
    differential**, so its pair was read as an absolute position — 446,000″ out,
    the whole sky. Fixed by accepting a `relative` prefix in `is_differential`.
24. **The Strugnell-Taylor catalogue writes civil dates, not astronomical
    ones.** The reader adds `+12 h` to every pre-1925 epoch
    (`ASTRONOMICAL_DAY_OFFSET`), which is right for files transcribed from
    nineteenth-century publications but wrong for a modern re-reduction. The
    day fractions in `sm0034` peak at 5.76 h — a night observation on a civil
    clock, 17.8 h on an astronomical one. Fixed with a `civil_day` override
    field, which suppresses the shift. Pre-1925 PA residual 18.86° → 1.37°,
    separation 22.4″ → 0.19″. Every Mars/Uranus/Neptune dataset tested still
    prefers the shift, so it stays on by default.
25. **Strugnell type-2 `Δα` is in seconds of time, not arcseconds.** The
    descriptor's own comment says so. Read as arcseconds the first column is
    fifteen times too small: median residual +41″ → −1″. Fixed with a
    `row_first_units` override field.
26. **`sm0035`/`sm0034` station 136 is written in the equinox of date** — see
    §4. Fixed with `row_equinoxes_by_column` + `row_equinoxes_by`.
27. **`sm0034`'s `coordinates` label is a code list**, so its absolute rows were
    marked relative and never precessed. Fixed with an `observation_type`
    override field applied per row-type code — see §4.
28. **An `apparent` direction in the equinox of date is a *true* of-date one.**
    The descriptor's `reference_frame` and `epoch_of_equinox` are independent
    fields: "apparent" says aberration is included, "of date" says the axes are
    the mean equinox. A meridian circle measures against the *true* equator, so
    the nutation is in the numbers and must come out with the precession. Read
    as mean of date, the nutation is left in the residual as a sinusoid of up to
    18″ with the 18.6-year period of the lunar node — which over a ten-year
    window looks like a slow drift, and is what `sm0052`'s Hyperion/Iapetus/
    Titan/Rhea residuals were. `sm0052`'s right ascension correlates **+0.94**
    with the nutation in longitude. Fixed in `_precess_to_j2000`, which now
    takes the descriptor's `reference_frame` and promotes an of-date equinox to
    true-of-date when the frame is apparent. `sm0052` 20.0″ → 0.45″ rms with the
    −4.4″/yr drift gone; `sm0019` 22.7″ → 0.28″. Only those two datasets are
    affected: `sm0001` and `sm0033` are too sparse to tell, and every
    per-row-equinox dataset is `astrometric`.
29. **A satellite index the descriptor writes as a designation was not read.**
    Three separate defects, each of which put a whole dataset's rows on the
    wrong body:
    - The Saturnian descriptors write their satellite list as `S2 Enceladus: 2,`
      / `S3 Tethys : 188,`. `_FIELD` matched `key: value` with a key of words
      and spaces, so the designation of every entry but the first became a key
      of its own and the list kept one member. `sm0063` lists seven satellites
      and was read as Enceladus alone: 227″ rms where the per-satellite figure
      is 7.7″. A key may no longer end in a digit.
    - The index column is found by its description, and `sm0084` calls it
      `The satellite's index, N (1 — S1, 2 — S2, etc.)` where every other
      descriptor writes `number of satellite` or `index of satellite`. The
      column was not found, so all 6,487 rows took the first name: Mimas, at
      203″ rms where the per-satellite figure is 8.3″.
    - An index the descriptor's list does not name is the planet itself.
      `um0007` writes `0 for Uranus` and lists only U1–U5, so its 1,729 Uranian
      positions fell back to the first satellite and were modelled as Ariel.
      They are now attributed to the planet, which also gives `mm0019`'s 732
      Mars rows their own series instead of Phobos.
30. **A CDS table's units column was discarded, so a label with no unit read as
    degrees.** The parser kept the label and the explanation but dropped the
    units field, which is where a CDS table states the scale. `si0002` names its
    two value columns only `X` and `Y` and declares them `arcsec`; with the unit
    gone, `angular_unit` fell through to its "declination or delta" default of
    degrees and read 432,000 arcsec as 2.1 radians. The units are now appended
    to the description in brackets, and `angular_unit` honours a bracketed unit
    before any label heuristic — which also fixed `sm0020`, whose `DRA` is
    `[s]`, seconds of time, and was being read as degrees (15× too large).
31. **A CDS field one byte wide was read as a continuation of the column above
    it.** `si0002`'s month is `     6  I1    ---     Obs.M`, with no byte range,
    so `_FORMAT_BYTES` did not match and the line was appended to the previous
    column's description. The month then vanished and the epoch was wrong by
    months. `_FORMAT_BYTES_SINGLE` now reads it as its own column.
    - This shifted the column numbering of every CDS dataset, which broke four
      overrides written against the old, corrupted numbering: `sm0020` (9/10 →
      11/12), `sm0041` (10/11, unchanged — its `Xpos`/`Ypos` are in *pixels*,
      not arcsec), `sm0045` (9/10 → 12/13) and `si0003` (12/13, unchanged).
      `sm0041`'s note had claimed the pixel pair was the observable; it is not.
32. **A row that is not a measurement of a body was read as one.** `si0003`,
   `sm0039`, `sm0041` and `sm0045` write the plate centre's own position on rows
   whose subject code starts with `C` (`C*` is the centre's RA/Dec, `C5`/`C3` its
   offset from a satellite). Those rows are the astrometric solution the other
   rows were reduced against, not an observation of any satellite, and reading
   them as one put a phantom body in the system. A new `drop_rows` override
   field removes them; `si0003` then holds exactly the 124 rows its descriptor
   declares.
33. **A file that mixes absolute and relative rows was linked from the frame's
    kind, not the row's.** `si0003`'s descriptor declares an absolute RA/Dec
    pair, but every row it holds is an offset from another satellite. The
    harness built the link ends from the frame, so the reference body was never
    a transmitter and the model failed with "2 link ends found". `_link_ends`
    now takes the row's own kind and type.

34. **A satellite index with no name was spelled with the wrong planet's
    letter.** `_parse_satellites` fell back to `f"U{index}"` for an entry that
    carries an index and nothing else, which is right for Uranus and wrong for
    every other system. `so1037` lists Saturn's `19 - S19 : 7`, and the fallback
    made it `U19` — a designation that looks Uranian and matches nothing. The
    letter now comes from the descriptor's own planet.
35. **A per-year breakdown in a satellite list was read as more satellites.**
    `so0005` writes `S9-Phoebe : 7 (1995-1995 : 6, 1997-1997 : 1 )`: one body
    observed in two years. The parenthesised breakdown was split on its commas
    and produced a second "satellite" called `1997 : 1 )`. A parenthesised group
    is now dropped before the list is split.
36. **A bare `S<number>` was read as a provisional designation.** The outer
    descriptors write the IAU number that way: `so1037`'s "Number of the
    satellite (N sat): 19 - S19" means Saturn XIX, which is Ymir. A provisional
    designation always carries a slash, so `S19` is unambiguous, and
    `SATURN_NUMBERS` now maps 19-66 to their permanent names.
37. **A label that defines MJD was read as an offset from a Julian Date.**
    `so0005`'s epoch column is "Julian date in MJD (JD - 2400000.5) UTC", and
    `_EPOCH_REFERENCE_PATTERN` matched the `- 2400000.5` as a reference to add.
    Every epoch landed in the year 8566. The definition is now recognised and
    ignored. The same label also exposed a precedence bug: `"julian"` was tested
    before `"mjd"`, so the column was read as a Julian Date rather than an MJD.
38. **Two Saturnian names are misspelled in the outer descriptors.**
    `Erriapo` for Erriapus and `Hyrokkin` for Hyrrokkin. Both are the IAU
    spelling with a letter dropped, and the ephemeris knows only the IAU one.
39. **The 2000 and 2003 discoveries are still written as designations.** All
    thirteen were named in 2007, and `so1001`'s rows are Ymir, Paaliaq, Tarvos
    and Ijiraq. `SATELLITE_NAMES` now folds them.
40. **A Fortran table writes its exponent with a `D`.** `jg0001`'s coordinates
    are `0.600000000D+01`; `pd.to_numeric` reads that as text, so every value
    column came back empty. `_to_numeric` now rewrites `D`/`d` to `e`.
41. **A unit may be scaled by a power of ten.** `ji0009` stores its offsets in
    units of 10⁻⁵ degree, written `degres*10^5`. The plain table matched `deg`
    inside `degres` and read the value as whole degrees, putting every residual
    a hundred thousand times too large. `_SCALED_UNIT` is now tested first and
    the exponent is subtracted.
42. **A calendar component is not an epoch.** `jg0004` carries a year, a month
    and a Julian Date but no day, so the calendar branch cannot run; `_EPOCH`
    contains `"year"`, so "Year of the moment of observation" was taken for the
    epoch and every row was dated to 1 January. A column naming an instant
    outright (`_EPOCH_MARKERS`) now wins, and the calendar components are
    excluded from the fallback.
43. **A calendar with no time of day is not the instant.** `jg0004` gives the
    year, month and day and then a JD with five decimals. Reading the calendar
    alone put every observation fifteen hours early, which showed as a
    systematic −120″ to −180″ RA offset on all four moons. The JD is now
    preferred when there is no hour column.
44. **A descriptor may write a local offset into the timescale's name.**
    `jg0010` records its times as `UTC-3h`, which the resolver read as plain
    UTC. Io moves about 28″ in three hours, so the dataset was 19″ out. The new
    `time_scale_offset_hours` override adds the offset back.
45. **A descriptor may omit a column from its numbered list.** `jg0004` numbers
    its columns 1, 2, 3, 3, 4, … — the day of the month is missing — so every
    column after the month was named one place too early and the JD was read as
    the month. `jg0001` omits all six date fields, which only its ASCII-art
    table shows. Both are fixed with an explicit `columns` map.
46. **A descriptor may swap two satellites.** `jg0042` lists "J3 - Callisto"
    and "J4 - Ganymede"; J3 is Ganymede. Read as written, the two moons'
    positions are exchanged and each residual is about 800″.
47. **A satellite index may name a body the descriptor's list omits.**
    `jg0010`'s `N sat` carries 5 (Jupiter) and 14. The paper's title is
    "Astrometric observations of Amalthea **and Thebe**", and code 14 is Thebe:
    read as Amalthea it is 115″ out, read as Thebe 4.2″.
48. **A shadow transit is not a satellite position.** `jg0017`'s index codes
    1001 and 1003 record where Io's and Ganymede's shadows fell on Jupiter's
    disc. They are dropped.

---

## 7. Known source defects (not reader bugs — leave them)

Recorded in the per-dataset `note` fields. Do not spend time on these.

- **`sm0058`** — four defects: 13 rows in 1981 drop the declination sign (the
  degree field is an integer and truncates to zero); row 872 has RA hour `37`;
  1974 Iapetus rows 1230–1232 repeat one RA across three nights; 1972 Enceladus
  rows 35–37 are ~1° off in RA at telescope 2 only. One Dec row at 6,114″ (1981)
  and two RA rows at ~70–76″ (1972) survive the reader fixes.
- **`mm0023`** — 51 rows with a missing declination sign.
- **`mm0001`** — PA is 180° out at four of sixteen stations (Pulkovo 481,
  Cambridge 503, Paris 7, Oxford 996).
- **`uo0024`** — duplicated rows.
- **`um0030`** — Oberon RA bias; **`um0003`** — 1995-08-07 cluster;
  **`um0120`** — PA convention.
- **`sm0069`** — 1875–1886 micrometric position angles and separations from
  Saturn's centre (Hollis, Lewis, Thackeray, Downing, Maunder, Nash). The
  separation residual is ~20% of the measured separation (median 16.6″ on a
  median 62.6″), which is the precision of the instrument, not a reader defect.
  Its PA is also poor for Tethys/Dione (−35°/−38° medians) for the same reason.
- **`sm0034`/`sm0035`** — 15 type-1 X/Y rows are >100″ out: station 780 on
  1979-02-28 and 1979-03-23 (12 rows, up to 1,382″), plus singletons at station
  77 (2 rows) and station 119 (1 row). Genuine bad measurements.
- **`sm0074`/`sm0079`** — a declination between −1 and 0 degrees is written as a
  bare `0` in the degree field with no sign anywhere, so `0 6 13.983` composes
  to +0.1039° where the true value is −0.1039°. 17 rows on the 1981-03-30 plate
  are 750″ out in declination. The file prints its own (O-C) declination
  residual, but that is measured against the catalogue position rather than the
  ephemeris, so it cannot tell a lost sign from a genuinely small positive
  declination. Left as published.
- **`sm0034`/`sm0035` observatory 999** — 96 Hyperion rows from 1967–1976 carry
  observatory code 999 (unknown station) and sit at a median +17.5″ in right
  ascension. That is the 1965–1980 Hyperion signal, and it is a station-position
  defect rather than a reader bug.
- **`sm0058`** — 43 rows across many satellites and years are more than 50″ out
  (up to 5,400″), scattered rather than clustered. Genuine source defects.
- **`si0003` Calypso–Tethys** — the ten rows coded `143` (Calypso against
  Tethys, 1996) read −11″ in RA where the ephemeris predicts −45,000″: the
  separation is off by a factor of ~4,000, so the pair cannot be what the code
  says. The same file's Calypso–Rhea rows (`145`, 1995) are 1.3″ and its
  Helene–Rhea rows (`125`) are 3.1″, so the reader is right for the other three
  series. The `Nsat` column agrees with the code (3 for `143`, 5 for `145`), so
  the file is self-consistent and the defect is in the published values.
- **`si0004`, `si1001`, `si1003`, `si1004`** — one-dimensional observables: a
  separation from Saturn's centre projected onto the ring major axis, and an
  apparent distance from the centre signed by which side of the planet the
  satellite is on. Neither is a direction, so neither can be modelled as an
  angular position. Marked `unsupported` with the reason.
- **22 outer designations are in no kernel.** `S/2004 S 8`, `S/2004 S 9`,
  `S/2004 S 10`, `S/2004 S 11`, `S/2004 S 14`–`S/2004 S 16`, `S/2004 S 18`–
  `S/2004 S 20`, `S/2004 S 22`, `S/2004 S 23`, `S/2004 S 25`, `S/2004 S 27`,
  `S/2004 S 30`, `S/2004 S 32`, `S/2004 S 33`, `S/2004 S 35`, `S/2004 S 38`,
  `S/2006 S 4`, `S/2006 S 6` and `S/2007 S 1` appear in the descriptors but in
  no published SPK. `so1013`, `so1015`, `so1018`, `so1020`, `so1022`–`so1024`,
  `so1036` and `so1037` observe them and cannot be modelled.
- **`so0002`, `so0027`** — topocentric at observatory 9999 (Pik Terskol), which
  is not in the MPC catalogue the harness places stations from.
- **`so0047`, `so1044`** — Cassini-centred, and no Cassini trajectory kernel is
  available (§2).
- **`si0005`–`si0008`, `si1007`–`si1009`** — Cassini-centred datasets. The
  Cassini trajectory is not in any kernel available here: the merged
  `180927AP_RE_90165_18018.bsp` carries the Saturnian satellites but no segment
  for NAIF `-82` relative to anything but itself. The Gaia-centred `si0007` and
  `si0008` *do* read, once `gaia_flp.bsp` and `de440.bsp` are loaded.

### Not a defect: the Titan PA "bimodality"

17,297 of the PA rows are measured against **another satellite** (Tethys 4,506,
Rhea 4,312, Dione 2,223, Titan 1,735, Enceladus 1,338, Mimas 771), not against
Saturn. Mixing reference satellites in one histogram is bimodal by construction.
The example's own per-series statistics show Titan PA means near zero (rms
15–26°). A corrected sky-basis probe (Earth→Saturn, not Saturn→Earth) shows the
measured Titan-vs-Rhea PA histogram matches the true PA histogram's two-lobed
shape. **Real geometry, not a reader artefact.**

---

## 8. Deferred

- **`tudat.py`'s `to_observation_collection()`** is written against the
  pre-#905 API and will not work.
- **`frames.py` and `gnomonic.py`** are ported but not wired in.
  `convert_standard_frame` has no callers, so the per-row equinox fix has no
  downstream consumer yet.
- **`NSDBCache.put`** cross-device `os.replace` failure.
- **The EOP C01 file** is a local workaround.
- **Jupiter** — galilean done; inner (`ji*`) and outer (`jo*`) remain.
- **Saturn inner and outer** categories.
- **Mars** — PA 87.2°, separation 19.9° still poor.
- **Tests** — explicitly deferred by the user, though existing test files were
  updated.
- **The zone-offset sign bug** also exists in this repository's
  `time_scales.py`.
- **Unrelated C++ changes** in the tudatpy working tree
  (`include/tudat/basics/checkedPointer.h`, `expose_exceptions.cpp`,
  `CMakeLists.txt`, `compiler.cmake`, `src/tudat/basics/CMakeLists.txt`,
  `tests/test_tudat/src/basics/*`) were left alone and not committed.

---

## 9. Diagnostic techniques that worked

- **Compare the recorded RA/Dec against each candidate body's ephemeris
  position.** If no satellite matches, the frame is wrong, not the satellite.
- **Distinguish a station error from an equinox error by the slope.** A constant
  offset across all satellites at one station is a station/reduction error; an
  offset that *grows at the precession rate* (~−167″/yr in RA, +53″/yr in Dec at
  RA 153°, Dec 12.5°) is an equinox error.
- **Test equinox hypotheses directly.** Precess the *true* position to each
  candidate equinox and compare to the file value. The correct hypothesis
  collapses the bias to ~0. Do not reason about it — measure it.
- **Scope a per-row defect by grouping on every candidate key** (station,
  reference code, year, telescope) before choosing the fix's scope. The
  station-136 case looked like a station defect and was a per-reference-code
  equinox defect.
- **When a residual distribution looks bimodal, first check whether the series
  are actually comparable.** Group by every column the example groups by
  (`satellite`, `reference_satellite`, `coordinate_kind`, `observation_type`,
  `observatory_code`) before concluding a distribution is wrong.
- **Verify `src/` and `build/src/` agree** before trusting a probe result.

### Traps that cost time

- **Probe-side errors masquerading as reader defects.** Several "defects" were
  the probe's fault: passing degrees where `precess_radec` wants radians;
  comparing Saturn-centric positions to Earth-based RA/Dec; mishandling a
  negative-declination sign when recomputing from raw sexagesimal; **reading the
  wrong column index** (the equinox code is column 12, the centre code is 13 —
  using 13 as the equinox code produced a completely wrong scope analysis).
  Verify the probe before blaming the reader.
- **A stale `build/src` copy** produced a phantom 12-hour epoch shift that cost
  several turns.

### Probe API

```python
from tudatpy.data_input.data_retrieval.nsdb import NSDBDownloader, formatter, parse
from tudatpy.data_input.data_retrieval.nsdb.cache import NSDBCache
from tudatpy.data_input.data_retrieval.nsdb.corrections.overrides import overrides

d = NSDBDownloader(base_url="https://nsdb.imcce.fr/obspos/OBS_COLL/S/",
                   cache=NSDBCache("/tmp/nsdb_cache"))
entry  = d.fetch("sm0035")
record = parse(entry.descriptor_path)
frame  = formatter.read_frame(record, entry.data_path, overrides.get("sm0035"))
data   = formatter._read_data(entry.data_path, record, overrides.get("sm0035"))
```

`DatasetRecord` has `format_columns` (not `columns`), `informations` (not
`parameters`), `sections`, `contents`, `satellites`, `observatories`,
`telescopes`, `telescope_index`, `reference`, `comments`, `unparsed`.
`FormatColumn` has `index`, `description`, `start`, `end` — `start`/`end` are
`None` for whitespace-split datasets. `_epoch_layout` takes a list of column
**names**, not `FormatColumn` objects.

---

## 10. NSDB server facts

nginx, returns `ETag`/`Last-Modified`. Category pages live at
`OBS_COLL/m{planet}{cat}.html` — **at `OBS_COLL/`, not in the planet
subdirectory** — and are `<PRE>` fixed-width text.

| planet | inner | main | outer |
|---|---|---|---|
| Neptune | `mnepoinn` (ni) | `mnepomai` (nm) | `mnepoout` (no) |
| Uranus | `murpoinn` (ui) | `urpomai` (um) | `murpoout` (uo) |
| Pluto | — | `mplpomai` (pm) | — |
| Mars | — | `mmapomai` (mm) | — |
| Saturn | `msapoinn` (si) | `msapomai` (sm) | `msapoout` (so) |
| Jupiter | `mjupoinn` | `mjupogal` | `mjupoout` |

### Strugnell-Taylor layout (`sm0034`, `sm0035`, `sm0036`, `sm0039`, `sm0044`)

Descriptor column numbers (1-based). **These are not whitespace token indices** —
column 9 holds two tokens, so token `n` is descriptor column `n` up to 8 and
`n + 1` from 10 onwards.

| col | meaning |
|---|---|
| 5 | `ET-UTC` in seconds — **a correction, not a time of day** |
| 8 | observation type: 0=absolute, 1=X/Y, 2=differential, 3=PA/separation |
| 9 | subject/reference satellite as `Ns*10+Nr`; single digit for absolute; `C5`/`C6`/`C*` for plate centre |
| 10, 11 | presence flags — **per value, not per row** |
| 12, 13 | the two values |
| 14 | equinox code: 0=B1950, 1=date, 2=J2000 — **not always truthful, see §4** |
| 15 | centre code: 0=topocentric, 1=geocentric, 2=heliocentric |

A raw row, with token indices annotated:

```
101 1977 12  9.869421 47.5 136 38 0 3  11  153.105942   12.530269 0 1  0.9 99.9
 0    1   2      3      4   5  6  7 8   9      10          11     12 13  14   15
```

So in a probe, `p[10]`/`p[11]` are the values, `p[12]` the equinox code and
`p[13]` the centre code. Reading `p[13]` as the equinox code silently produces a
completely wrong scope analysis — this cost a full round of probing.

Units: type 0 in degrees, types 1–2 in arcseconds, type 3 PA in degrees beside
separation in arcseconds.

Presence flags are per-value: for type 3, `f1=1,f2=0` means PA present and
separation absent. 8,671 rows are PA-only, 8,559 separation-only.

### Saturn catalogue quirks

- `sm0034` is the union of `sm0035` and `sm0036`.
- `sm0053`/`sm0054` share 44 positions; `sm0073` overlaps `sm0068`; `sm0079` is
  nearly identical to `sm0074`.
- Unsupported: `sm0021`, `sm0022` (CCD pixel coordinates), `sm0076` (position
  along a reference line).

---

## 11. Next steps, in order

1. **Decide what to do about `sm0058`'s outliers** — one Dec row at 6,114″
   (1981) and two RA rows at ~70–76″ (1972). These are genuine bad measurements,
   not reader defects. The handover's §5 records "no statistical outlier
   rejection" as an explicit user decision, so document rather than filter.
2. **Decide what to do about the 15 bad type-1 X/Y rows** in `sm0034`/`sm0035`
   (station 780, 1979-02-28 and 1979-03-23; station 77 and 119 singletons).
   Same call.
3. Then pick up §8 in whatever order the user wants.

Done and committed as `91ee133`: the `sm0035`/`sm0034` station-136 equinox fix
(§4), the `sm0034` absolute-row misclassification, the civil-day shift, the
type-2 seconds-of-time unit, the opposition-index year, and `sm0020`'s
`relatives` label. `sm0069`'s separation figure was investigated and is a
source defect, not a reader bug (§7).

Done after that: the apparent/true-of-date nutation fix (§6 item 28), which
removed the 1992–1997 Hyperion sinusoid, and the satellite-index fixes (§6 item
29), which took `sm0063` from 227″ to 7.7″ and `sm0084` from 203″ to 8.3″.

The 1965–1980 Hyperion signal is `sm0034`/`sm0035` observatory code 999
(unknown station), a source defect (§7). `sm0058`'s scattered 43 bad rows and
`sm0074`/`sm0079`'s missing declination sign are also source defects, left as
published.

Done after that: the Saturn **inner** category. Four reader defects were fixed
(§6 items 30–33): the CDS units column, the one-byte field, the plate-centre
rows, and the row-level link ends. 13 of 17 datasets now read, at 0.82″ median
dRA/dDec. The four that do not are one-dimensional observables (§7). The
Cassini-centred datasets remain unmodelled for want of a trajectory kernel.

The harness gained a `REFERENCES` map, because the inner satellites are measured
against Rhea, Tethys and Titan, which are main-category moons and have to be in
the system of bodies for the link ends to name them. It also gained Gaia support
(`si0007`, `si0008` read at 0.156″ and 0.056″) and a launch target,
`NSDB: Saturn inner`.

Done after that: the Saturn **outer** category. Six reader defects were fixed
(§6 items 34–39): the planet letter in an index fallback, a per-year breakdown
read as satellites, a bare `S<number>` read as a designation, an MJD definition
read as an epoch offset, two misspelled names, and thirteen designations that
have since been named. 84 of 92 datasets now read, at 0.2885″ median RA/Dec.
The 8 that do not are 6 Cassini-centred and 2 at a station the MPC catalogue
lacks (§7). A launch target, `NSDB: Saturn outer`, was added.

Done after that: the Jupiter **galilean** category, the first Jupiter work. A
`JupiterNSDB` reader was written (Jupiter's catalogue pages sit at the root,
`mjupogal.html`, not under `J/`), and nine reader defects were fixed (§6 items
40–48): Fortran `D` exponents, a power-of-ten unit, a calendar component taken
for the epoch, a calendar with no time of day, a local offset written into the
timescale's name, two descriptors that omit a column from their numbered list, a
descriptor that swaps two satellites, a satellite index naming a body the list
omits, and shadow transits. 33 of 37 datasets now read, at 0.0435″ median RA/Dec
and 0.1150″ dRA/dDec — the best category in the corpus. `jg0014` is marked
unsupported (mutual-phenomena separation); `jg0001` needs a per-row observatory
code it does not carry; three are spacecraft-centred.
