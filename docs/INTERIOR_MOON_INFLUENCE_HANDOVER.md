# Interior-moon influence: handover

Status as of 2026-12-11.  This document is self-contained: it records what was
investigated, what was changed, how to reproduce it, and what is still open, so
the work can continue on another machine.

---

## 1. The question

The chapter-5.1 study (`workflow/chapters/interior_moon_influence.smk`) compares
dynamical models for Triton's orbit.  The base case (`jacobson2009`) showed a
much larger mean-motion / transverse error against the SPICE ephemeris than the
point-mass-moons variant.  The original suspicion was that Neptune's GM was set
differently in the two cases, and that the base case's GM might need adjusting.

**Conclusion: the GM is not the cause, and adjusting it cannot fix the base
case.**  The error comes from the inner moons being absent from the base model.
The GM sweep added here demonstrates that.

---

## 2. What was found

### 2.1 Both cases use the same GM

Read from the constructed `SystemOfBodies` at runtime:

| Case | Neptune gravity GM (km³/s²) | Code path |
|---|---|---|
| `prop_base` | 6 835 099.502440 | `_setup_gravity_neptune_jacobson2009()` |
| `prop_point_mass` | 6 835 099.502440 | same deprecated path |

`jacobson2009_point_mass_moons.yaml` only overrides the integrator and adds the
inner-moon bodies; `Neptune.gravity.type` stays `Jacobson2009`, so both variants
land in the hard-coded function in `src/orbitdet/simulation/environment.py`
(around line 747):

```python
mu_N = 6836527.100580397 - 1427.598140725034  # km^3/s^2
```

### 2.2 That GM is wrong in three ways

- `6836527.100580397` is DE440 **`BODY8_GM`** — the Neptune *barycenter*, i.e. the
  **system** GM (planet + every satellite).  This is the "system" value that was
  not documented.
- What is subtracted is `1427.598`, the **Jacobson (2009) Table 1** Triton GM —
  not the DE440 kernel value `BODY801_GM = 1428.495463`.  So a paper value is
  mixed into a kernel-derived total.
- The result is **3.643 km³/s² (−5.33 × 10⁻⁷ relative) below** the correct
  planet-only value `BODY899_GM = 6 835 103.145462`.

### 2.3 The real cause is the missing moons, plus a kernel confound

The two variants also used **different kernels**, hence a different Triton
ephemeris:

- `prop_base` → `kernels/jacobson2009` (`de421` + `nep097`)
- `prop_point_mass` → `kernels/nep098`

At 1989-08-25 Triton differs by **76 km / 891 m/s** between them.

A 2×2 (dynamics × kernel) at fixed GM showed:

| Dynamics | nep097 | nep098 |
|---|---|---|
| base (no moons) | −3.51 × 10⁻⁶ | −2.32 × 10⁻⁶ |
| point-mass | +2.49 × 10⁻⁷ | +2.49 × 10⁻⁷ |

Once the moons are modelled, the kernel choice stops mattering.  The base case
drifts ~14× worse and its error tracks the `nep097` ephemeris specifically.

### 2.4 GM sensitivity is not Keplerian

`dn/n = +1.07 × 10⁻⁶` for `dμ/μ = +5.33 × 10⁻⁷` — twice the Keplerian `½·dμ/μ`
expectation.  The phase error is dominated by unmodelled *periodic*
perturbations, so GM acts as a proxy for missing dynamics rather than a mass
correction.  The GM that zeroes the drift is ≈ 6 835 110 km³/s², i.e. ~2.5× the
inner-moon mass above the physical planet value — a coincidence, not physics.

---

## 3. What was changed

### 3.1 New dynamics configs

A shared base plus two variants.  All are identical except for
`bodies_to_create.Neptune.gravity.gravitational_parameter`: same J2/J4, same
reference radius, same rotation model, same kernels.  The inner moons are **not**
modelled — no point masses, no quadrupole augmentation — so the GM is the only
handle on their mass.

| File | Variant | Field GM (km³/s²) | Includes |
|---|---|---|---|
| `conf/dynamics/jacobson2009_gm_sweep.yaml` | base | 6 835 103.145462 | planet only (default) |
| `conf/dynamics/jacobson2009_gm_planet_only.yaml` | **B** | 6 835 103.145462 | planet only |
| `conf/dynamics/jacobson2009_gm_planet_plus_inner_moons.yaml` | **E** | 6 835 106.330562 | planet + inner moons |

### 3.2 New propagation configs

`conf/interior_moon_influence/prop_gm_planet_only.yaml` and
`prop_gm_planet_plus_inner_moons.yaml`, both `defaults: /interior_moon_influence/prop_base`.

### 3.2b The DE440-Triton point-mass variant

`prop_point_mass_de440_triton` is the point-mass model with the parent field GM
derived from the DE440 Triton GM instead of the Jacobson (2009) one:

| Variant | Field GM (km³/s²) | Triton GM subtracted from `BODY8` |
|---|---|---|
| `prop_point_mass` | 6 835 099.502440 | `Triton_Jac` = 1 427.598140725034 |
| `prop_point_mass_de440_triton` | 6 835 098.605117 | `BODY801` = 1 428.495462910464 |

Both keep the DE440 system total `BODY8`, so the effective two-body GM is
identical; only the split between the central field and the propagated body
changes.  The 0.897322 km³/s² difference is exactly the Triton GM discrepancy,
so the pair isolates that choice.

Triton's own GM is already DE440 in **both** variants: `Triton` uses `central`
gravity, which resolves through `gm_de440.tpc` to `BODY801`.  The Jacobson
Triton GM only ever enters through the hard-coded field GM in
`_setup_gravity_neptune_jacobson2009`.  The inner moons keep the Brozovic et al.
(2020) Table 5 values unchanged.

The new dynamics config expresses Neptune's field through
`spherical_harmonic_augmented` rather than the deprecated `Jacobson2009` type,
because the latter hard-codes its GM and cannot be overridden from the config.
J2, J4 and the reference radius are Jacobson's, so the field is identical apart
from the GM.

### 3.3 Workflow

`VARIANTS` in `workflow/chapters/interior_moon_influence.smk` is now:

```python
VARIANTS = [
    "prop_base",
    "prop_point_mass",
    "prop_point_mass_de440_triton",
    # "prop_ring_approximation",
    "prop_wang2023",
    "prop_gm_planet_only",
    "prop_gm_planet_plus_inner_moons",
]
```

Figure labels were extended to match in `fig_rsw_vs_spice.yaml` (6),
`fig_equinoctial_difference.yaml` (6) and `fig_rsw_difference.yaml` (5).

### 3.4 Tests

`test/test_gm_sweep_configs.py` (12 tests) pins each variant's GM, J2/J4, the
absence of point-mass moons, the effective-GM ordering, that the kernels and
epochs are held fixed, and that the DE440-Triton variant differs from
`prop_point_mass` only in the parent GM.  Run with:

```bash
python -m pytest test/test_gm_sweep_configs.py -q
```

### 3.5 Removed

Variants C (`system − Triton`), D (`system − Triton, Jacobson`) and H
(`Wang − Triton`) were implemented and then removed on request.  Their configs,
prop configs, results, tests and labels are gone.  If they are wanted again, the
GM values are in section 5.

---

## 4. Results

All five variants, same `nep098` kernel, transverse (S) separation from SPICE in
km.  The arc runs 1900–2050 but only the forward part from the initial epoch
(1989-08-25) is shown.

| Variant | Rate (km/yr) | 1999 | 2019 | 2039 | 2050 |
|---|---|---|---|---|---|
| Jacobson (2009) | +322 | 3 010 | 9 450 | 15 891 | 19 433 |
| Point-mass moons | −34 | −320 | −1 004 | −1 682 | **−2 053** |
| Wang et al. (2023) | −54 | −560 | −1 642 | −2 717 | −3 164 |
| GM: planet only (B) | +174 | 1 630 | 5 118 | 8 610 | 10 532 |
| GM: planet + inner moons (E) | +45 | 423 | 1 331 | 2 242 | **2 745** |

**Reading:** B (moons ignored) is ~2× better than the base case purely from the
GM correction.  E (moons absorbed into GM) is ~7× better than the base case and
~4× better than B — but still 33% worse than point-mass, and it overshoots the
physical system mass by 7.7 km³/s².  So the inner moons matter, and representing
them as mass in the central field is a partial substitute at best.

---

## 5. GM reference values

All km³/s².  `BODY*` values are from `data/kernels/gm_de440.tpc`.

| Symbol | Value | Meaning |
|---|---|---|
| `BODY8` | 6 836 527.100580397 | DE440 Neptune **system** (planet + all satellites) |
| `BODY899` | 6 835 103.145462294 | DE440 Neptune **planet only** |
| `BODY801` | 1 428.495463 | DE440 Triton |
| `Triton_Jac` | 1 427.598140725034 | Triton, Jacobson (2009) Table 1 |
| `Wang_sys` | 6 836 525.210 | Neptune system, Wang et al. (2023) Table 1 |
| `Σinner` | 3.1851 | Naiad + Thalassa + Despina + Galatea + Larissa + Hippocamp + Proteus |

TudatPy applies the central body's GM and the propagated body's GM separately,
so any system GM must have Triton subtracted.  The **effective** two-body GM
governing Triton's orbit is `field GM + BODY801`.

Derived combinations (for reference if the removed variants are reinstated):

| ID | Field GM | Includes | Effective GM | Δ vs `BODY8` |
|---|---|---|---|---|
| A | 6 836 527.100580 | system | 6 837 955.596 | +1 428.5 |
| B | 6 835 103.145462 | planet | 6 836 531.641 | +4.5 |
| C | 6 835 098.605117 | planet + inner + Nereid + irregulars | 6 836 527.100580 | 0.000 |
| D | 6 835 099.502440 | as C, Jacobson Triton | 6 836 527.998 | +0.897 |
| E | 6 835 106.330562 | planet + inner moons | 6 836 534.826 | +7.7 |
| F | 6 835 095.420017 | planet + Nereid + irregulars | 6 836 523.915 | −3.2 |
| G | 6 835 096.317340 | as F, Jacobson Triton | 6 836 524.813 | −2.3 |
| H | 6 835 097.611859 | Wang system − Triton | 6 836 526.107 | −1.0 |
| I | 6 835 094.426759 | Wang − Triton − inner (double count) | 6 836 522.922 | −4.2 |

---

## 6. How to reproduce

```bash
conda activate NeptuneOD

# Config tests
python -m pytest test/test_gm_sweep_configs.py -q

# Full study (5 propagations + 3 figures + per-model figures)
snakemake --snakefile workflow/Snakefile all_interior_moon_influence --cores 5

# Dry run first, to see the job list
snakemake -n --snakefile workflow/Snakefile all_interior_moon_influence
```

Runtime is ~8 minutes with 4 cores.  Outputs land in
`results/interior_moon_influence/`:

- `prop_*/propagation_result.tudat` — one per variant
- `rsw_vs_spice.pdf` — every variant vs SPICE, overlaid
- `equinoctial_difference.pdf` — propagated minus SPICE equinoctial elements
- `rsw_difference.pdf` — each variant minus the base
- `prop_*/figures/rsw_vs_spice/rsw_vs_spice.pdf` — one figure per variant

---

## 7. Open items

1. **`prop_base.yaml` now defaults to `kernels: nep098`.**  It previously used
   `nep097`.  This makes the comparison apples-to-apples, but it means the
   committed `prop_base` result changed.  Confirm this is intended.

2. **The base case still uses the deprecated `Jacobson2009` path**, so its GM is
   invisible in the composed config (the diff shows `<absent>` for every gravity
   field).  Migrating `jacobson2009.yaml` to `spherical_harmonic_augmented` would
   make it inspectable — at which point variant B becomes redundant, since it
   would *be* the base case.

3. **The deprecated path has a live bug.**  `results/interior_moon_influence/prop_base/errors.log`
   shows `TypeError: 'float' object is not subscriptable` at
   `R_eq = radii_km[0] * 1e3` — `radii_km` is now a float.  The function only
   runs because the committed result predates that edit; it will crash on a
   clean re-run.

4. **`jacobson2009_ring_approximation.yaml` counts the inner moons twice.**  It
   sets GM `6835097.612e9` *and* lists the moons in `perturbing_bodies` for the
   J2/J4 augmentation.  It is currently commented out of `VARIANTS`.

5. **`Wang2023.yaml`'s comment is wrong.**  It claims the subtraction yields
   `6835097.612`, but the arithmetic it lists gives `6835094.427` — the prose
   subtracts the inner moons twice.  The config uses the prose's number.

6. **The legend is misleading.**  "Jacobson (2009)" and "GM: planet only (B)" are
   the same model differing only by a GM tweak (verified: identical J2/J4,
   radius and rotation; `dμ = +3.643 km³/s²`).  The labels should make that
   explicit, or a reader will assume different physics.

---

## 8. Files touched

New:

```
conf/dynamics/jacobson2009_gm_sweep.yaml
conf/dynamics/jacobson2009_gm_planet_only.yaml
conf/dynamics/jacobson2009_gm_planet_plus_inner_moons.yaml
conf/dynamics/jacobson2009_point_mass_moons_de440_triton.yaml
conf/interior_moon_influence/prop_gm_planet_only.yaml
conf/interior_moon_influence/prop_gm_planet_plus_inner_moons.yaml
conf/interior_moon_influence/prop_point_mass_de440_triton.yaml
test/test_gm_sweep_configs.py
```

Modified:

```
workflow/chapters/interior_moon_influence.smk   (VARIANTS)
conf/interior_moon_influence/fig_rsw_vs_spice.yaml            (labels)
conf/interior_moon_influence/fig_equinoctial_difference.yaml  (labels)
conf/interior_moon_influence/fig_rsw_difference.yaml          (labels)
```

Note: `conf/interior_moon_influence/` and `workflow/chapters/interior_moon_influence.smk`
are untracked in git, so `git status` will not show the label edits as
modifications.
