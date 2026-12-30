# Gaia pre-fit residuals: handover

Status as of 2026-12-16.  This document is self-contained: it records what was
investigated, what was changed, what was decided, and what is still open, so the
work can continue on another machine.

---

## 1. The question

Two requests, in order.

**Phase 1.** Examine `src/orbitdet/data/gaia.py` and
`src/orbitdet/data/gaia_source.py`, determine whether Nereid
(`source_id` `-4293959294`) is queryable through the tudatpy `GaiaQuery`
implementation, and if so implement a pre-fit residual rule per
`docs/WORKFLOW_RULE_FORMAT.md`, placing all configs where Triton's live.

**Phase 2.** Move the new pre-fit rules into their own chapter folder, add
Galatea and Larissa pre-fit residuals from Gaia, and perform the same
periodicity/systematics analyses that `workflow/chapters/gaia_residual_systematics.smk`
performs on Triton's **post-fit** residuals — but on the **pre-fit** residuals of
Triton, Nereid, Galatea and Larissa.

**Phase 1 is complete and verified.  Phase 2 is planned with decisions locked;
no Phase 2 code has been written.**

---

## 2. Phase 1 — what was found

### 2.1 Nereid was already queryable

No change to `gaia.py` or `gaia_source.py` was needed.  `-4293959294` resolves in
`gaiadr4.sso_source` with `number_mp = 0` and `denomination = 'nereid'`, and the
archive returns **452 observations across 52 transits** (2014-10 → 2019-11).

### 2.2 The real blocker was the kernel set

**Nereid is absent from `nep097.bsp`**, so a new kernel set was required.  Two
candidate kernels carry Nereid:

| Kernel | Carries Nereid | Effect on Triton |
|---|---|---|
| `nep105.bsp` | yes | none — carries no Triton |
| `nep098_part-1.bsp` | yes | **replaces Triton, moving it up to 473 m** over the fitted arc |

`nep105.bsp` was chosen.  `nep098_part-1.bsp` would silently change the subject of
every Triton figure in the chapter.  With `nep105` loaded last, Triton and
Neptune stay bit-identical to NEP097 (verified 0.0 m at three epochs).

### 2.3 Nereid's ephemeris is `direct_spice`, not `interpolated_spice`

Triton is interpolated because it is the *propagated* body and the fit needs a
tabulated history it can interrogate cheaply.  Nereid is not propagated here, and
the residuals are meant to be taken against the kernel ephemeris itself.
Interpolating would fold a Lagrange approximation into the reference the residuals
are measured from, which is exactly what the stage is trying to report.

Nereid carries no gravity model: `gm_de440.tpc` has no GM for it, so it cannot be
a perturber or a propagated body.  It is a link end only.

---

## 3. Phase 1 — what was changed

### 3.1 Files created

| File | Purpose |
|---|---|
| `conf/kernels/nep097_gaia_nereid.yaml` | `nep097_gaia` + `nep105.bsp` loaded **last** |
| `conf/dynamics/jacobson2009_gaia_nereid.yaml` | Nereid (`direct_spice`) + Gaia (`tabulated_from_gaia`) |
| `conf/datasets/gaia_nereid.yaml` | Dataset, `diameter: 340000.0` |
| `conf/collection/gaia_nereid_collection.yaml` | Collection |
| `conf/prefit_residuals/coll_gaia_nereid.yaml` | Collection stage config |
| `conf/prefit_residuals/calc_gaia_nereid.yaml` | Residual stage config |
| `conf/prefit_residuals/fig_radec_gaia_nereid.yaml` | RA/Dec figure config |
| `conf/prefit_residuals/fig_scan_gaia_nereid.yaml` | Scan-frame figure config |

### 3.2 Files edited

- `workflow/chapters/prefit_residuals.smk` — added Nereid to `SOURCES` /
  `FIGURES`, two rules, docstring.
- `conf/prefit_residuals/README.md`
- `test/test_kernel_coverage.py`

### 3.3 Deliberately reverted

A `gaia_nereid` entry was added to `conf/tables/_source_labels.yaml` and then
**reverted**.  Do not re-add it: it is dead config.  The only tables reading
`source_labels` consume the Triton-only estimation collection, so with
pre-fit-only scope Nereid gets no row in `prefit_residual_summary` or
`gaia_transit_error_components`.

---

## 4. Phase 1 — results

- Clean 4-job rebuild produced 452 rows with `observed_object = Nereid` and
  `source_set_id = gaia_nereid`.
- Residuals **0.097″ RMS / 0.66″ max** (Triton comparison: 0.103″ / 0.61″).
- Figure titles confirmed via `pdftotext`.
- Full suite: **2287 passed**.  `ruff check` clean.
- Negative tests: removing `nep105.bsp` failed correctly; swapping in
  `nep098_part-1.bsp` was caught by the Triton-shift test detecting a real 473 m
  displacement.

---

## 5. Phase 2 — decisions locked

| Question | Decision |
|---|---|
| How to fix Galatea/Larissa body naming? | **`denomination`** — widen `_target_names_for_bodies` to also override when the archive denomination matches the requested name |
| Which bodies get the periodicity analyses? | **Four** — Triton, Nereid, Galatea, Larissa |
| What should the new chapter read? | **Pre-fit only**, for all four bodies |

---

## 6. Phase 2 — the blocker and its fix

### 6.1 The MPC-number keying issue

Verified against `gaiadr4.sso_source`:

| Body | `source_id` | `number_mp` | `denomination` | Obs |
|---|---|---|---|---|
| Triton | `-4293959295` | 0 | triton | 420 |
| Nereid | `-4293959294` | 0 | nereid | 452 |
| Galatea | `-4284966556` | **74** | galatea | 547 |
| Larissa | `-4284955676` | **1162** | larissa | 391 |

A collision check confirmed **no real asteroid occupies MPC 74 or 1162** — those
numbers are the moons' own DR4 SSO entries.

Gaia assigns `number_mp = 0` to Triton and Nereid but real MPC numbers to Galatea
and Larissa.  That difference propagates through tudatpy:

- `_object_key_column` keys by `number_mp` when non-zero → Galatea's object key is
  `74`, Larissa's is `1162`.
- `_body_name_for_object` returns `str(object_key)` for non-zero `number_mp` →
  body names `"74"` and `"1162"`.
- `_target_names_for_bodies` (`src/orbitdet/data/gaia.py:565`) only overrides keys
  where `number_mp == 0`, so it returns an **empty dict** for these two.

This is not cosmetic.  `correct_observations` (`src/orbitdet/data/gaia.py:480`)
resolves the body name and then requires it to exist in the `SystemOfBodies`; with
the name `"74"` it raises `ValueError: Correction not possible for 74`.  This sits
on the live path:

```
create_gaia_dataset → GaiaSource.frame_from_config → _apply_corrections → correct_observations
```

So **Galatea and Larissa pre-fit residuals cannot be produced today without a code
change** — unlike Nereid, which needed none.

### 6.2 The agreed fix

Widen the override condition in `_target_names_for_bodies` so an object key maps to
the requested target name when:

- `number_mp == 0` (existing behaviour), **or**
- the archive's own `denomination` matches the requested name, case-insensitively
  (new).

This leaves asteroid behaviour untouched — an asteroid's denomination never equals
its MPC-number string — while giving Galatea and Larissa proper body names.

---

## 7. Phase 2 — remaining work

### 7.1 Naming fix

`src/orbitdet/data/gaia.py` — `_target_names_for_bodies` (~line 565).  Called from
`correct_observations` (line 526) and `to_tudat` (lines 623, 644).

### 7.2 New chapter

Create `workflow/chapters/gaia_prefit_residuals.smk` and move the Gaia pre-fit
rules there from `workflow/chapters/prefit_residuals.smk`.  Keep output paths
unchanged so nothing downstream breaks.

- The Snakefile auto-includes `workflow/chapters/*.smk` — no registration needed
  for the file itself.
- **But** `workflow/Snakefile`'s `rule all` explicitly lists each chapter's
  aggregator (`rules.all_<chapter>.input`).  The new chapter's aggregator
  (`all_gaia_prefit_residuals`) **must be added to `rule all`** or it will not
  build by default.
- The non-Gaia rules in `prefit_residuals.smk` (ground-based, Voyager) stay where
  they are.

### 7.3 Galatea and Larissa configs

Mirror Nereid's set for each body: kernel set, dynamics, dataset, collection,
`coll_*` / `calc_*` stage configs, and `radec` / `scan` figure configs.

Kernel coverage (verified):

| Body | NAIF ID | Kernel |
|---|---|---|
| Galatea | 806 | `nep098_part-2.bsp` |
| Larissa | 807 | `nep098_part-3.bsp` |

Both span 1799-12-31 → 2199-12-30, covering the Gaia arc.
`conf/kernels/nep097_gaia_inner_moons.yaml` already loads all three `nep098` parts
and then `nep097.bsp` **last** (so Triton stays on NEP097).  This is the same
load-order pattern Nereid's kernel set uses, so it very likely already covers both
moons — **confirm with a SPICE coverage check rather than assuming.**

### 7.4 Periodicity diagnostics

Replicate the five diagnostics plus the table from `gaia_residual_systematics.smk`
for all four bodies, reading **pre-fit** artifacts.

| Figure | What it shows |
|---|---|
| `transit_mean_autocorrelation` | Edelson-Krolik discrete correlation, ±1.96/√N white-noise band, Ljung-Box Q |
| `transit_mean_semivariogram` | Nugget / sill / range; no stationary-mean assumption |
| `transit_mean_sine_scan` | Fitted sinusoid amplitude at named physical periods |
| `transit_mean_periodogram` | Lomb-Scargle, peak period + false-alarm probability |
| `transit_mean_magnitude_correlation` | Residual vs G magnitude (photocenter test) |

Plus table `gaia_residual_systematics` — one row per diagnostic × scan-frame
component.

**Path change only:** the template reads post-fit artifacts
(`results/final_ephemeris/postfit/gaia/residuals/`); the new chapter reads pre-fit
(`results/prefit_residuals/<source>/prefit/`).  The reductions and plotters are
source-agnostic.

**The one generalization needed:** `NAMED_PERIODS` at
`src/orbitdet/visualization/residual_systematics.py:103` hardcodes
`("Triton rotation", 5.877)` alongside Gaia spin (0.25 d), synodic month (29.53 d),
Gaia precession (63 d) and annual (365.25 d).  Rotation periods differ per body:

| Body | Rotation period |
|---|---|
| Triton | 5.877 d |
| Nereid | ~0.48 d |
| Galatea | ~0.428 d |
| Larissa | ~0.554 d |

So the named-period list must become **body-aware**.

**Duplication to unify:** the same list is duplicated as a literal at
`src/orbitdet/analysis/tables/gaia_residual_systematics.py:76`.  Unify so the
figure and the table cannot drift.

### 7.5 Tests and docs

- Extend `test/test_kernel_coverage.py` for Galatea and Larissa.
- Update the chapter README and the config READMEs.

### 7.6 Verification

- Clean rebuild of the new chapter.
- Residual sanity check against the Phase 1 numbers.
- Full `pytest`.
- `ruff check`.

---

## 8. Open items

**Table shape.**  Whether the new chapter should produce one combined table across
all four bodies, or one table per body, was never resolved.  Recommendation: **one
table per body**, matching the existing `gaia_residual_systematics` table's
per-body structure and avoiding a schema that mixes bodies in one file.  Confirm
with the user before implementing.

---

## 9. How to reproduce

```bash
# Phase 1 — the Nereid pre-fit rules
conda run -n NeptuneOD snakemake --snakefile workflow/Snakefile --cores 4 \
    results/prefit_residuals/gaia_nereid/prefit/observations.tudat

# Dry run first, to see the job list
conda run -n NeptuneOD snakemake --snakefile workflow/Snakefile --cores 4 -n \
    all_prefit_residuals

# Tests
conda run -n NeptuneOD python -m pytest

# Lint
conda run -n NeptuneOD ruff check
```

---

## 10. Environment notes

- Run Python via `conda run -n NeptuneOD python ...`.
- Tests via `conda run -n NeptuneOD python -m pytest`.
- Snakemake: `conda run -n NeptuneOD snakemake --snakefile workflow/Snakefile --cores 4 <targets>`.
- Rules use `hydra_dependencies(...)` / `python_dependencies(...)` from
  `orbitdet.reproducibility`; `RESULTS_ROOT` is a global in the Snakefile.
- **The Gaia TAP archive is unreliable** — frequent HTTP 500s.  Queries need retry
  loops.  A working pattern is a `requests.post` to
  `https://gea.esac.esa.int/tap-server/tap/sync` with `REQUEST=doQuery`,
  `LANG=ADQL`, `FORMAT=csv`, wrapped in ~10 retries with a 6 s sleep.
- Gaia query results are cached on disk for one week under
  `~/.cache/orbitdet/gaia_query_cache/` (joblib), keyed on the query keys.

---

## 11. Files touched

### Phase 1 — created

```
conf/kernels/nep097_gaia_nereid.yaml
conf/dynamics/jacobson2009_gaia_nereid.yaml
conf/datasets/gaia_nereid.yaml
conf/collection/gaia_nereid_collection.yaml
conf/prefit_residuals/coll_gaia_nereid.yaml
conf/prefit_residuals/calc_gaia_nereid.yaml
conf/prefit_residuals/fig_radec_gaia_nereid.yaml
conf/prefit_residuals/fig_scan_gaia_nereid.yaml
```

### Phase 1 — edited

```
workflow/chapters/prefit_residuals.smk
conf/prefit_residuals/README.md
test/test_kernel_coverage.py
```

### Phase 2 — to be created

```
workflow/chapters/gaia_prefit_residuals.smk
conf/kernels/nep097_gaia_galatea.yaml
conf/kernels/nep097_gaia_larissa.yaml
conf/dynamics/jacobson2009_gaia_galatea.yaml
conf/dynamics/jacobson2009_gaia_larissa.yaml
conf/datasets/gaia_galatea.yaml
conf/datasets/gaia_larissa.yaml
conf/collection/gaia_galatea_collection.yaml
conf/collection/gaia_larissa_collection.yaml
conf/prefit_residuals/{coll,calc,fig_radec,fig_scan}_gaia_{galatea,larissa}.yaml
conf/gaia_prefit_systematics/*.yaml
```

### Phase 2 — to be edited

```
src/orbitdet/data/gaia.py
src/orbitdet/visualization/residual_systematics.py
src/orbitdet/analysis/tables/gaia_residual_systematics.py
workflow/Snakefile
workflow/chapters/prefit_residuals.smk
test/test_kernel_coverage.py
```

---

## 12. Key file reference

| File | Why it matters |
|---|---|
| `workflow/chapters/gaia_residual_systematics.smk` (356 lines) | The template to replicate: 5 figure rules + table rule + `all_` aggregator |
| `workflow/chapters/prefit_residuals.smk` | Currently holds the Nereid rules that must be **moved** |
| `workflow/Snakefile` (47 lines) | Auto-includes chapters; `rule all` needs the new aggregator added |
| `conf/gaia_residual_systematics/` | 5 figure YAMLs + README — config templates |
| `conf/gaia_residual_systematics/table_gaia_residual_systematics.yaml` | Table config |
| `src/orbitdet/analysis/systematics.py` (652 lines) | Pure reductions: `transit_series`, `discrete_autocorrelation`, `semivariogram`, `sine_scan`, `lomb_scargle_false_alarm` |
| `src/orbitdet/visualization/residual_systematics.py` | Plotter classes; `NAMED_PERIODS` at line 103 |
| `src/orbitdet/analysis/tables/gaia_residual_systematics.py` | Table producer; duplicated `_NAMED_PERIODS` at line 76 |
| `src/orbitdet/data/gaia.py` (688 lines) | `correct_observations` (480), `_target_names_for_bodies` (565), `to_tudat` (594) |
| `src/orbitdet/data/gaia_source.py` | `GaiaSource`; `_apply_corrections` (~line 158) |
| `src/orbitdet/observations/gaia.py` | `create_gaia_dataset` factory |
| `tudatpy/src/tudatpy/data/gaia/gaia.py` | `_body_name_for_object` (~278), `_object_key_column` (~68) |
| `docs/WORKFLOW_RULE_FORMAT.md` (1327 lines) | Rule-format spec all new rules must follow |
| `test/test_kernel_coverage.py` | Pins kernel-set choices |
