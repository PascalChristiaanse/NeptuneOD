# Astrometric Observation Database: Extended Design

## 1. Goals

The base model tracks astrometric observations by source, object, observatory and citation. This extension adds:

1. **Weight matrices** for a GLS solver. They are sparse across observation groups, so each block is at most about 100x100, and they must be queryable for analysis.
2. **O-C residuals** (observed minus calculated) against a reference model.
3. **Derived statistics** (reduced chi-squared, normalized residuals) that tie residuals to weights, so behavior can be analyzed per observer, data source, catalog and so on.

## 2. Design decisions

1. **Weights are indexed by scalar component, not by observation.** An RA/Dec observation contributes two rows to a weight matrix. A matrix block therefore needs an explicit mapping `(observation, component) -> matrix index`. Cross-correlations (RA-Dec within an observation, or between observations) follow naturally.
2. **Weighting and the calculated model are separate entities.** O-C depends only on the reference model (orbit fit, ephemeris). Normalized residuals and chi-squared depend on the model *and* the weights. Re-weighting the same residuals (e.g. debiased vs. raw uncertainties) should not duplicate or recompute O-C.
3. **Covariance is the canonical stored form.** W = C^-1 is derived. Normalized residuals need the Cholesky factor of C, and a covariance is easier to inspect and validate (diagonal = sigma^2).
4. **`Reference` is renamed `Citation`.** "Reference" is overloaded, since there is now also a reference model for O-C.
5. **A weight block is self-describing about its basis.** A covariance is only interpretable together with the frame it was built in. Every block therefore records a `basis_kind` and the parameters of that basis, rather than leaving the construction implicit.
6. **The rotation that defines a basis is either given or measured.** A scan angle is deterministic geometry; a position-angle/separation position angle is itself a measured component. Both induce the same `T^T C T` transformation, so they share one mechanism and differ only in where the angle comes from.
7. **Covariance blocks may be singular.** A one-dimensional relative measurement (position angle with no separation, or the reverse) yields a rank-deficient block. `WeightBlock` records `rank` and `is_psd` so the solver can accept these deliberately rather than treating them as corrupt input.
8. **The basis is a congruence, not an eigen-decomposition.** The rotation is known from geometry or from a measured component, and is applied as `T^T C T`. It is never obtained by diagonalizing the stored matrix. The two coincide only when the native block is already diagonal, which is a special case rather than the definition.
9. **The rotation is per member, not per block.** A block spanning several observations is diagonal in a *block-diagonal* frame, where each sub-block carries its own rotation. The rotation therefore lives on `WeightBlockMember`, and `basis_kind` describes the block's structure rather than naming a single angle.
10. **Measurements keep their natural per-type tables.** `MeasurementEquatorial`, `MeasurementCartesian`, `MeasurementScan` and `MeasurementPolar` each hold one row per observation with the columns that type actually has, so a correlation coefficient is a pair property and a range check is a column constraint. The residual and weight layers still index scalar components, so a thin `MeasurementComponent` registry provides one stable `component_id` per scalar.
11. **There is no `ComponentType` table.** The component conventions (ordinal, angularity, wrap period, role) are fixed per measurement type and documented in prose, not stored as rows. A lookup table for four immutable conventions adds a join and a failure mode without adding information.

## 3. Entity-relationship diagram

```mermaid
erDiagram
    DataSource ||--o{ SourceCollection : contains
    SourceCollection ||--o{ Dataset : partitioned_into
    Object ||--o{ Dataset : identifies_target
    Observatory ||--o{ Dataset : observed_at
    Citation ||--o{ Dataset : documented_by
    Dataset ||--o{ Observation : contains

    Observation ||--|{ MeasurementComponent : has
    Observation ||--o| MeasurementEquatorial : measured_as
    Observation ||--o| MeasurementCartesian : measured_as
    Observation ||--o| MeasurementScan : measured_as
    Observation ||--o| MeasurementPolar : measured_as
    MeasurementComponent ||--o{ ReportedCovariance : row_i
    MeasurementComponent ||--o{ ReportedCovariance : col_j

    WeightingScheme ||--o{ WeightBlock : contains
    WeightBlock ||--|{ WeightBlockMember : indexes
    MeasurementComponent ||--o{ WeightBlockMember : participates
    FrameOrientation ||--o{ Observation : orients
    FrameOrientation ||--o{ WeightBlockMember : orients
    MeasurementComponent ||--o{ WeightBlockMember : rotation_from

    ReferenceModel ||--o{ Residual : produces
    MeasurementComponent ||--o{ Residual : has

    ReferenceModel ||--o{ Evaluation : evaluated_in
    WeightingScheme ||--o{ Evaluation : weighted_by
    Evaluation ||--o{ BlockStat : has
    WeightBlock ||--o{ BlockStat : summarized_by
    Evaluation ||--o{ ResidualStat : has
    MeasurementComponent ||--o{ ResidualStat : summarized_by

    DataSource {
        int id PK
        string name
        string description
        string url
    }
    SourceCollection {
        int id PK
        int source_id FK
        string external_id
        string title
        string url
    }
    Dataset {
        int id PK
        int collection_id FK
        int object_id FK
        int observatory_id FK
        int citation_id FK
        string coordinate_system
        string observation_type
        string frame_center
        string original_equinox
        string original_reduction
        string receptor_type
        string time_scale
        string reduction_catalog
    }
    Observation {
        int id PK
        int dataset_id FK
        datetime observation_time
        int frame_id FK "nullable, shared frame orientation"
    }
    Object {
        int id PK
        string designation
        string object_type
    }
    Observatory {
        int id PK
        string observatory_code
        string name
    }
    Citation {
        int id PK
        string citation
        string doi
    }

    MeasurementEquatorial {
        int id PK
        int observation_id FK
        float ra "radians, [0, 2pi)"
        float dec "radians, [-pi/2, pi/2]"
        float sigma_ra_reported "diagonal, sqrt of C_ii"
        float sigma_dec_reported
        float corr_ra_dec_reported "null when not published"
        string original_unit
        string derivation_method "null if reported by source"
    }
    MeasurementCartesian {
        int id PK
        int observation_id FK
        float x
        float y
        float sigma_x_reported
        float sigma_y_reported
        float corr_xy_reported "null when not published"
        string original_unit
        string derivation_method
    }
    MeasurementScan {
        int id PK
        int observation_id FK
        float along_scan
        float across_scan
        float sigma_al_reported
        float sigma_ac_reported
        float corr_al_ac_reported "null when not published"
        string original_unit
        string derivation_method
    }
    MeasurementPolar {
        int id PK
        int observation_id FK
        float position_angle "radians, [0, 2pi)"
        float separation "radians, >= 0"
        float sigma_position_angle_reported
        float sigma_separation_reported
        float corr_pa_sep_reported "null when not published"
        string original_unit
        string derivation_method
    }
    MeasurementComponent {
        int id PK
        int observation_id FK
        string measurement_type "equatorial | cartesian | scan | polar"
        int measurement_id FK "polymorphic, enforced by trigger"
        int component_idx "0 or 1, ordinal within the measurement"
        float value "denormalized scalar, for indexing"
        string original_unit
        float sigma_reported "denormalized diagonal"
        bool is_primary
    }
    ReportedCovariance {
        int component_i PK "component_i less than component_j"
        int component_j PK
        float covariance "off-diagonal only, stored once"
        string origin "e.g. gaia_transit_systematic"
        string group_key "source-defined grouping"
    }

    WeightingScheme {
        int id PK
        string name
        string description
        string matrix_kind "covariance"
        datetime created_at
    }
    WeightBlock {
        int id PK
        int scheme_id FK
        int size_n
        blob cov_packed "upper triangle, row-major"
        blob chol_packed "optional cached L"
        string dtype
        string label
        string basis_kind "canonical | diagonal | block_diagonal | block_diagonal_low_rank"
        string rotation_source "given | measured | derived | none"
        json basis_params "e.g. {psi: 1.23, dec: -0.4}"
        int rank "null means full rank"
        bool is_psd
        int low_rank_r "null when no low-rank term"
        blob low_rank_factor "n x r, null when absent"
        string derivation_method "how the block was built"
    }
    WeightBlockMember {
        int block_id PK
        int component_id PK
        int scheme_id FK
        int matrix_index
        float sigma_marginal
        int frame_id FK "nullable, per-member rotation"
        int rotation_component_id FK "nullable, measured rotation"
        int sub_block_index "which diagonal sub-block, null if none"
    }

    FrameOrientation {
        int id PK
        string kind "scan | detector | roll | pole | custom"
        float angle
        string angle_unit
        string reference_axis "e.g. north_through_east"
        float wrap_period "pi for axial, 2pi for polar"
        string handedness "right | left"
        string source "reported | derived"
    }

    ReferenceModel {
        int id PK
        string name
        string kind "orbit_fit | ephemeris | catalog"
        int parent_id FK
        string software
        string model_version
        string force_model
        datetime epoch
        int n_fit_params
        json parameters
        datetime created_at
    }
    Residual {
        int model_id PK
        int component_id PK
        float calculated
        float residual "O minus C"
        string unit
        bool used_in_fit
        string reject_reason
    }
    Evaluation {
        int id PK
        int model_id FK
        int scheme_id FK
        int n_components
        int n_fit_params
        float chi2
        float reduced_chi2
        string basis_convention "frame the stored stats were computed in"
    }
    BlockStat {
        int evaluation_id PK
        int block_id PK
        int n_components
        float chi2
    }
    ResidualStat {
        int evaluation_id PK
        int component_id PK
        float normalized_residual
        float chi2_contribution
    }
```

## 4. Changes to existing entities

| Entity | Change | Reason |
|---|---|---|
| `Reference` | Renamed to `Citation`; `Dataset.reference_id` becomes `citation_id` | Avoids confusion with `ReferenceModel` |
| `Dataset` | Added `reduction_catalog` | The star catalog used in the reduction is often the dominant systematic in residuals, so it is useful as a grouping variable |
| `Observation` | Added `frame_id` (nullable FK) | Replaces the bare `scan_angle` column: the orientation is a shared, reusable entity rather than a per-row float |
| `MeasurementEquatorial` | Kept, with `sigma_ra_reported`, `sigma_dec_reported` and `corr_ra_dec_reported` added | The reported uncertainties stay on the table that owns the pair, so the correlation is a pair property rather than a row in a generic covariance table |
| `MeasurementScan` | Kept, with `sigma_al_reported`, `sigma_ac_reported` and `corr_al_ac_reported` added | Same reason: the along/across pair is the natural unit |
| `MeasurementCartesian` | Kept, with `sigma_x_reported`, `sigma_y_reported` and `corr_xy_reported` added | Same reason |
| `MeasurementPolar` | New table for position-angle/separation pairs | The pair is a measurement in its own right, not a derived equatorial row |

The per-type tables are the measurement layer. Each holds one row per observation and carries the columns that type actually has, so a correlation coefficient is a pair property and a range check is a column constraint. The residual and weight layers index scalar components, so a thin `MeasurementComponent` registry provides one stable `component_id` per scalar and points back at the owning row through `(measurement_type, measurement_id)`.

`ComponentType` is dropped. The component conventions are fixed per measurement type and documented in section 7 rather than stored as rows.

## 5. New entities

### 5.1 Measurement layer

The per-type tables (`MeasurementEquatorial`, `MeasurementCartesian`, `MeasurementScan`, `MeasurementPolar`) hold the measurements themselves, one row per observation, with the columns that type actually has. They are described in section 4.

- **`MeasurementComponent`**: a thin registry giving every scalar component a stable surrogate key. One row per measured scalar, with `component_idx` the ordinal within its measurement. `measurement_type` plus `measurement_id` is a polymorphic reference to the owning per-type row, enforced by a trigger. `value`, `original_unit` and `sigma_reported` are denormalized copies so that the residual and weight layers can be indexed and filtered without joining four tables. The registry is what lets `Residual`, `WeightBlockMember` and `ResidualStat` carry a single clean `component_id` foreign key while the measurement layer stays typed.
- **`ReportedCovariance`**: correlations *between* components of different observations, which no per-type table can express. Within-pair correlations are columns on the per-type tables instead.

### 5.2 Weighting

- **`WeightingScheme`**: a named, complete weighting choice (e.g. "reported sigmas", "debiased + inflated", "Gaia-correlated"). It owns a set of blocks that together cover the weighted observations.
- **`WeightBlock`**: one dense covariance block. `cov_packed` holds the upper triangle in row-major order (at most 5,050 doubles, about 40 KB, for 100x100). `chol_packed` optionally caches the Cholesky factor L. `label` can record the grouping that defined the block. The basis fields are described in section 5.3.
- **`WeightBlockMember`**: maps a `component_id` to `matrix_index` within a block. `sigma_marginal = sqrt(C_ii)` is stored so that SQL analysis (filtering or grouping by sigma) does not need to unpack blobs. `scheme_id` is denormalized here to enforce uniqueness. The per-member rotation fields are described in section 5.3.

### 5.3 Measurement basis

A covariance block is only interpretable together with the frame it was built in. A block that is diagonal in a rotated frame becomes non-diagonal once expressed in the canonical frame, and the rotation is not recoverable from the numbers alone. The basis is therefore stored explicitly.

**The operation is a congruence, not a diagonalization.** The rotation `T` is known — from geometry or from a measured component — and is applied as

    C_canonical = T^T C_native T

It is never obtained by diagonalizing the stored matrix. The two coincide only when `C_native` is already diagonal, which is the common case but not the definition. This distinction matters because an eigen-decomposition is not reproducible when eigenvalues are degenerate or nearly so, whereas a known rotation is exact.

**Block structure.** `WeightBlock.basis_kind` names the structure of the block, not a single angle:

| `basis_kind` | Structure | Rotation |
|---|---|---|
| `canonical` | already in the stored frame | none |
| `diagonal` | `C = Q Lambda Q^T` | derived, one per block |
| `block_diagonal` | `C = T (blockdiag(C_i)) T^T` | known, one per sub-block |
| `block_diagonal_low_rank` | `C = T (blockdiag(C_i)) T^T + U U^T` | known, plus a low-rank term |

The eigen-decomposition is the `diagonal` case with sub-block size 1. Gaia is `block_diagonal` with sub-block size 2, one sub-block per transit.

**Where the rotation lives.** `WeightBlockMember` carries the rotation, because it varies per observation:

- **`WeightBlockMember.frame_id`**: set when the rotation is *given* by geometry. Points at a `FrameOrientation`.
- **`WeightBlockMember.rotation_component_id`**: set when the rotation is *measured*. Points at the `MeasurementComponent` registry row that carries the angle, which resolves through `(measurement_type, measurement_id)` to `MeasurementPolar.position_angle`.
- **`WeightBlockMember.sub_block_index`**: which diagonal sub-block the member belongs to, so the block-diagonal structure is explicit rather than implied by `matrix_index` ordering.

`WeightBlock.rotation_source` records `given`, `measured`, `derived` or `none` for the block as a whole, so a consumer knows whether to look for a frame, a component, or neither.

**`FrameOrientation`**: a reusable orientation. `kind` names the physical origin (`scan`, `detector`, `roll`, `pole`, `baseline`, `limb`, `almucantar`, `line_of_sight`, `motion`, `parallactic`, `zenith`). `angle` is the rotation, `reference_axis` records the zero point (e.g. `north_through_east`), `wrap_period` distinguishes an axial angle (period pi, where psi and psi + pi describe the same line) from a polar one (period 2pi), and `handedness` fixes the sense. `source` records whether the angle was reported by the source or derived during ingest. Sharing one row across many observations keeps the table small and makes "group by scan angle" a join rather than a float comparison.

**Low-rank term.** A common-mode systematic — a frame rotation error, a catalog error, a shared reference star — correlates every member of a block and cannot be expressed as a block-diagonal frame. It is stored as `low_rank_factor` (`n x r`) with `low_rank_r = r`, giving `C = blockdiag + U U^T`. `rank` then means the rank of the full matrix including this term, which is distinct from the block-diagonal rank.

**Other fields.**

- **`WeightBlock.basis_params`**: the numeric parameters actually used to build the block (for example `{psi: 1.23, dec: -0.4}`), so the block can be re-derived and audited even if the referenced frame is later revised.
- **`WeightBlock.rank` / `is_psd`**: a block may be deliberately rank-deficient (see section 7.4). `rank` is null for a full-rank block.
- **`Evaluation.basis_convention`**: the frame in which `BlockStat` and `ResidualStat` were computed. Without it, a stored `normalized_residual` is ambiguous between the canonical and the native frame.

### 5.4 Residuals and evaluation

- **`ReferenceModel`**: the calculated side of O-C (orbit fit, ephemeris, catalog). `parent_id` tracks lineage across fit iterations, for example after outlier rejection. `parameters` holds the solution (JSON) and `n_fit_params` is used for degrees of freedom.
- **`Residual`**: per component, stores `calculated` and `residual = O - C`, with the observed value read from the registry. `used_in_fit` and `reject_reason` flag rejected observations. These still get residuals so outliers can be studied.
- **`Evaluation`**: a `(ReferenceModel, WeightingScheme)` pair with its global chi-squared and reduced chi-squared. This makes it possible to compare weightings on identical O-C.
- **`BlockStat`**: chi-squared per weight block for an evaluation.
- **`ResidualStat`**: per-component `normalized_residual` and `chi2_contribution` for an evaluation.

## 6. Constraints and indexes

**Uniqueness**

- `WeightBlockMember (scheme_id, component_id)` is unique, so each component sits in exactly one block per scheme.
- `WeightBlockMember (block_id, matrix_index)` is unique.
- `Residual (model_id, component_id)` is the primary key.
- `Evaluation (model_id, scheme_id)` should be unique.
- `MeasurementComponent (observation_id, measurement_type, component_idx)` is unique.
- `MeasurementComponent (measurement_type, measurement_id, component_idx)` is unique.
- Each per-type measurement table has `observation_id` unique, so an observation has at most one measurement row per type.

**Indexes**

- `Residual (component_id)`
- `WeightBlockMember (component_id)`, `WeightBlockMember (block_id)`
- `MeasurementComponent (observation_id)`, `MeasurementComponent (measurement_type, measurement_id)`
- `Dataset (observatory_id)`, `Dataset (collection_id)`, `Dataset (reduction_catalog)`

**Integrity checks (application level)**

- `size_n` must match the number of members in the block.
- The covariance diagonal must equal `sigma_marginal^2`, and the matrix must be symmetric positive semi-definite.
- Every component with `used_in_fit = true` should have a block membership in the scheme being evaluated.
- `rotation_source` must be consistent with the member fields: `given` requires `frame_id`, `measured` requires `rotation_component_id`, `derived` and `none` require neither.
- `sub_block_index` must be null when `basis_kind` is `canonical` or `diagonal`, and must be in `0..size_n/2` when it is block-diagonal.
- `rank` must be null or in `1..size_n`, and must be consistent with the eigenvalues of `cov_packed` plus the low-rank term.
- `low_rank_r` and `low_rank_factor` must be set together, and `low_rank_factor` must have `size_n` rows and `low_rank_r` columns.
- `MeasurementComponent.measurement_id` must reference a row of the table named by `measurement_type`. This is a polymorphic reference, so it is enforced by a trigger rather than a foreign key.
- `MeasurementComponent.value` and `sigma_reported` must agree with the corresponding column of the owning measurement row, so the denormalized copies cannot drift.
- Per-type range checks: `dec` in `[-pi/2, pi/2]`, `ra` and `position_angle` in `[0, 2pi)`, `separation >= 0`, all reported sigmas `> 0`, all reported correlations in `[-1, 1]`.
- A per-type row must have at least one measured component, and a component marked not-given must not appear in the registry.

## 7. Conventions

**Component index.** `component_idx` is 0 or 1 and is interpreted by the measurement type of the owning row:

| measurement_type | table | 0 | 1 |
|---|---|---|---|
| equatorial | `MeasurementEquatorial` | delta-alpha * cos(delta) | delta-delta |
| cartesian | `MeasurementCartesian` | x | y |
| scan | `MeasurementScan` | along-scan | across-scan |
| polar | `MeasurementPolar` | position angle | separation |

The conventions that a `ComponentType` table would have held are fixed per type and are listed here instead:

| measurement_type | angular | wrap period | role |
|---|---|---|---|
| equatorial | yes | 2pi for RA, none for Dec | measurement |
| cartesian | no | none | measurement |
| scan | yes | none | measurement |
| polar | yes for position angle, no for separation | 2pi for position angle | measurement |

No component is `auxiliary`. A scan angle is a frame descriptor, not a component: it has no residual and no weight, so it lives in `FrameOrientation` and never in the registry.

Document the tangent-plane convention for RA and wrap angles in `residual`. Otherwise RA residuals near 0 and 360 degrees will corrupt the statistics.

**Units.** `Residual.unit` is stored per row. Pick one canonical unit (e.g. arcseconds) for all statistics and convert at ingest.

**Reported vs. used uncertainties.** The `*_reported` columns on the per-type measurement tables are what the source published, and `MeasurementComponent.sigma_reported` is a denormalized copy for indexing. Weight blocks hold what is actually fed to the solver (after inflation, debiasing or correlation handling). Keeping both lets you analyze how the weighting changes results.

**Within-pair vs. cross-observation correlation.** The correlation between the two components of one measurement is a column on the owning per-type table (`corr_ra_dec_reported`, `corr_al_ac_reported`, and so on). `ReportedCovariance` is for correlations *between* components of different observations, which no per-type table can express.

### 7.1 The rotation that defines a basis

Two situations produce the same transformation and must not be conflated:

- **Given rotation.** The frame orientation is deterministic geometry. A scanning instrument measures along a direction fixed by the scan law, so the covariance is diagonal in the scan frame and the rotation is known exactly. The angle is *not* a measurement: it has no residual and no weight, and it belongs in `FrameOrientation`, not in `MeasurementComponent`.
- **Measured rotation.** The frame orientation is itself a measured quantity. A position-angle/separation pair is the canonical case: the position angle is a component with its own sigma and residual, and it also defines the frame in which the pair's covariance is diagonal.

Both reduce to the same operation. For a rotation `T` mapping the native frame to the canonical frame:

    C_canonical = T^T C_native T

This is a **congruence**, not an eigen-decomposition. `T` is known in advance; it is not recovered from `C`. The distinction is not pedantic:

- A congruence is exact and reproducible. A spectral decomposition is not, because the eigenvector frame is undefined when eigenvalues are degenerate and numerically unstable when they are nearly so.
- The eigenvalues are not the native sigmas. In the position-angle case they are `(rho^2 sigma_theta^2, sigma_rho^2)`, so the frame is recoverable but its interpretation is not.
- The two coincide only when `C_native` is already diagonal, which is the common case but not the definition.

For a scan frame, with `psi` the position angle of scan and `delta` the declination:

    C_scan = diag(sigma_AL^2, sigma_AC^2)
    T = [[sin(psi) cos(delta), cos(psi)],
         [cos(psi) cos(delta), -sin(psi)]]

For a position-angle/separation pair, with `theta` the position angle and `rho` the separation, the map to the tangent plane is

    delta_alpha cos(delta) = rho sin(theta)
    delta_delta            = rho cos(theta)

so the Jacobian is `J = R(-theta) diag(rho, 1)` and

    C_radec = R(-theta) diag(rho^2 sigma_theta^2, sigma_rho^2) R(-theta)^T

which is the scan case with `psi -> -theta` and `(sigma_AL, sigma_AC) -> (rho sigma_theta, sigma_rho)`. The position-angle pair is therefore a scan-frame covariance whose rotation angle is measured and whose angular sigma is scaled by the separation.

The only thing the schema must distinguish is where the angle comes from, which is exactly what `rotation_source` encodes. `given` reads the angle from `FrameOrientation`; `measured` reads it from `rotation_component_id`.

### 7.2 Block structure and the limits of a single angle

A block spanning several observations is not diagonal in one frame. For `m` observations it is diagonal in a **block-diagonal** frame:

    C = T (blockdiag(C_1, ..., C_m)) T^T,   T = blockdiag(T_1, ..., T_m)

Each `T_i` is the rotation for one observation, so the rotation is a property of the member, not of the block. For Gaia, `m` is the number of transits and each `C_i` is a 2x2 native block.

The scan frame *block*-diagonalizes `C`. It diagonalizes it only when each `C_i` is itself diagonal, which holds for Gaia but not in general: a transit with correlated along-scan and across-scan noise needs a further rotation inside its own sub-block.

A common-mode systematic breaks block-diagonality entirely. A frame rotation error, a catalog error or a shared reference star correlates every member of the block:

    C = T (blockdiag(C_1, ..., C_m)) T^T + sigma_sys^2 1 1^T

This is neither diagonal nor block-diagonal, and it is stored as the low-rank term `U U^T` described in section 5.3. The three structures form a hierarchy:

| Structure | Form | Rotation | Sub-block size |
|---|---|---|---|
| Diagonal | `C = Q Lambda Q^T` | derived | 1 |
| Block-diagonal | `C = T (blockdiag(C_i)) T^T` | known | k |
| Block-diagonal + low rank | `C = T (blockdiag(C_i)) T^T + U U^T` | known | k, rank r |

The eigen-decomposition is the first row with sub-block size 1. Gaia is the second row with `k = 2`.

### 7.3 Axial versus polar angles

A scan angle is *axial*: `psi` and `psi + pi` describe the same scan line with the along-scan sense reversed, so the natural period is `pi`. A position angle is *polar*: `theta` and `theta + pi` point in opposite directions, so the period is `2pi`. `FrameOrientation.wrap_period` records which applies. Grouping or averaging an axial angle without folding it to `[0, pi)` will produce a meaningless mean.

### 7.4 Rank-deficient blocks

A relative measurement is frequently one-dimensional. A row may carry a position angle with no separation, or a separation with no position angle, with the other marked not-given. In that case the unmeasured direction has infinite variance, so the block is rank-1 rather than full rank:

- position angle only: the block constrains direction but not distance, and the column space is spanned by `(sin(theta), cos(theta))`;
- separation only: the block constrains distance but not direction.

This is legitimate input, not corruption, so `WeightBlock.rank` records it and the solver must accept a singular block. Two consequences follow:

- `chi2 = r^T C^-1 r` is undefined for a singular block. Use the pseudo-inverse, or equivalently `||L^+ r||^2` with `L^+` the pseudo-inverse of the Cholesky factor, and record the rank so the degrees of freedom are counted correctly.
- As `rho -> 0` the Jacobian becomes rank-1 with column space spanned by `(sin(theta), cos(theta))`, but `theta` is undefined there. The block is not merely rank-deficient but ill-posed, so this is an ingest-time validation rule rather than a solver concern.

Rank-deficiency is not confined to relative measurements. Any one-dimensional projection produces it: an occultation constrains only the limb-tangent direction, an astrolabe only the almucantar, a radar range only the line of sight, an interferometer only the projected baseline. The `rank` field is therefore a general property of the block, not a special case for position-angle pairs.

### 7.5 Where the mechanism applies

The congruence mechanism is not specific to Gaia. It applies wherever a covariance is diagonal in a frame that is known independently of the data. The rotation is *given* when it comes from geometry:

| Case | What defines the frame |
|---|---|
| Scanning instruments (Hipparcos, Tycho, IRAS, 2MASS, WISE) | the scanning law |
| Drift-scan surveys (SDSS, Pan-STARRS, ZTF, Rubin/LSST) | the diurnal drift direction |
| Interferometry (VLBI, optical/IR) | the projected baseline |
| Occultations (lunar, asteroidal) | the limb tangent |
| Almucantar instruments (Danjon astrolabe, PZT) | the almucantar |
| Line-of-sight instruments (radar, SLR, Doppler spectroscopy) | the line of sight |
| Trailed or streak astrometry (fast movers, satellites) | the apparent motion |
| Detector-frame systematics (CTI, diffraction spikes, slit or IFU orientation) | the detector axes |
| Field rotation (alt-az telescopes, derotators) | the parallactic angle |
| Differential chromatic refraction | the zenith |

The rotation is *measured* when the angle is itself a component: position-angle/separation pairs from visual, micrometric, photographic, speckle, adaptive-optics or lucky imaging; a trail direction measured from the image rather than taken from the ephemeris; a measured jet or outflow position angle.

The rotation is *derived* when it comes from the data rather than from geometry or a measurement: the eigen-decomposition of a fitted or empirical covariance from an orbit fit, a plate solution or a stacked image. The mechanism still applies and still yields a diagonal block, but the rotation has no physical interpretation, so it is recorded as `derived` rather than as a named frame.

**Not the same mechanism.** A published (RA, Dec) covariance with a correlation coefficient is non-diagonal in the canonical frame, but no rotation is involved: the frame is already canonical and the block is simply not diagonal. That is the `ReportedCovariance` case. The distinction matters because a basis rotation is invertible and re-derivable from geometry, whereas a reported correlation is an empirical fact that can only be stored.

## 8. Statistics definitions

For a block with covariance C = L L^T and residual vector r (restricted to the block's members):

- **Chi-squared:** chi2 = r^T C^-1 r = ||L^-1 r||^2. This equals the sum of the `chi2_contribution` values in the block, and is stored in `BlockStat`. For a rank-deficient block use the pseudo-inverse and count only `rank` degrees of freedom. For a block with a low-rank term, apply the Woodbury identity rather than forming the dense inverse.
- **Normalized residual:** z = L^-1 r. For diagonal blocks this is r / sigma. For correlated blocks it is the decorrelated residual, which depends on the component ordering inside the block. An order-independent alternative is r_i / sqrt(C_ii), derivable from `sigma_marginal`. Record `Evaluation.basis_convention` so it is clear whether z is expressed in the canonical or the native frame.
- **Reduced chi-squared (global):** chi2 / (N - p), with N the number of used components and p = `n_fit_params`. Components in a rank-deficient block contribute `rank` rather than their nominal count to N.
- **Subset statistics** (per observatory, source, catalog): degrees of freedom are not well defined, so use chi2_subset / N_subset as a descriptive statistic, not a goodness-of-fit test.
- Only rows with `used_in_fit = true` enter N and chi2 for the fit statistics.

## 9. Example analysis query

Per-observatory and per-source residual behavior for one evaluation:

```sql
SELECT o.observatory_code, s.name AS source,
       COUNT(*) AS n,
       AVG(rs.normalized_residual) AS mean_z,
       SUM(rs.chi2_contribution) / COUNT(*) AS chi2_per_comp
FROM ResidualStat rs
JOIN MeasurementComponent mc ON mc.id = rs.component_id
JOIN Observation ob ON ob.id = mc.observation_id
JOIN Dataset d ON d.id = ob.dataset_id
JOIN Observatory o ON o.id = d.observatory_id
JOIN SourceCollection sc ON sc.id = d.collection_id
JOIN DataSource s ON s.id = sc.source_id
JOIN Residual r ON r.model_id = (SELECT model_id FROM Evaluation WHERE id = rs.evaluation_id)
              AND r.component_id = rs.component_id
WHERE rs.evaluation_id = :eval AND r.used_in_fit
GROUP BY o.observatory_code, s.name;
```

A pre-joined view over this chain (Residual -> MeasurementComponent -> Observation -> Dataset -> Observatory / SourceCollection -> DataSource) is recommended.

Residual behavior as a function of scan angle, which is the analysis the basis fields exist to enable:

```sql
SELECT fo.kind, fo.angle, COUNT(*) AS n,
       AVG(rs.normalized_residual) AS mean_z,
       SUM(rs.chi2_contribution) / COUNT(*) AS chi2_per_comp
FROM ResidualStat rs
JOIN WeightBlockMember wbm ON wbm.component_id = rs.component_id
JOIN WeightBlock wb ON wb.id = wbm.block_id
JOIN FrameOrientation fo ON fo.id = wbm.frame_id
WHERE rs.evaluation_id = :eval AND wb.rotation_source = 'given'
GROUP BY fo.kind, fo.angle;
```

Because the orientation is a shared row rather than a per-observation float, this groups exactly, and the same query works for a measured rotation by joining `rotation_component_id` instead.

Residual behavior by measurement type, which the per-type tables make a plain join rather than a discriminator lookup:

```sql
SELECT mc.measurement_type, mc.component_idx, COUNT(*) AS n,
       AVG(rs.normalized_residual) AS mean_z,
       SUM(rs.chi2_contribution) / COUNT(*) AS chi2_per_comp
FROM ResidualStat rs
JOIN MeasurementComponent mc ON mc.id = rs.component_id
WHERE rs.evaluation_id = :eval
GROUP BY mc.measurement_type, mc.component_idx;
```

The reported correlation is a column on the owning measurement row, so it can be inspected directly without unpacking a covariance blob:

```sql
SELECT COUNT(*) AS n, AVG(corr_ra_dec_reported) AS mean_corr
FROM MeasurementEquatorial
WHERE corr_ra_dec_reported IS NOT NULL;
```

## 10. Alternatives and simplifications

- **Fold the per-type tables back into one `MeasurementComponent` table.** A single table with a `measurement_type` discriminator and a `ComponentType` lookup is more compact and makes a new measurement type a data change rather than a schema change. The cost is that a correlation coefficient becomes a row in a generic covariance table rather than a column, and range checks become conditional rather than declarative.
- **Drop the registry and key the residual layer on `(observation_id, component_idx)`.** This removes the polymorphic reference and the trigger that enforces it, at the cost of a composite key in `Residual`, `WeightBlockMember` and `ResidualStat`, and of losing a single stable surrogate key for a scalar component.
- **Triplet storage for covariances.** Store `(block_id, i, j, value)` rows instead of blobs if you want every matrix element queryable in SQL. The cost is many more rows and slower solver loads.
- **Collapse `Evaluation`.** If a model is only ever evaluated with the scheme it was fit with, add `scheme_id`, `chi2` and `reduced_chi2` to `ReferenceModel`, and fold `normalized_residual` and `chi2_contribution` into `Residual`. `Evaluation`, `BlockStat` and `ResidualStat` then disappear.
- **Block grouping key.** If blocks follow a natural grouping (same station and night, same Gaia transit), add a `group_key` to `WeightBlock` so block construction can be derived and audited rather than only stored.
- **Inline the frame orientation.** If orientations are never shared, replace `Observation.frame_id` with a nullable `scan_angle` float on `Observation` and drop `FrameOrientation`. This is simpler but loses exact grouping by angle and the axial/polar convention, and it cannot express a measured rotation at all.
- **Store blocks in their native basis.** Keep `cov_packed` diagonal in the native frame and rely on `rotation_source` plus `basis_params` to rotate on load. More compact and more auditable, since `sigma_AL` and `sigma_AC` stay visible, but every consumer must apply the rotation itself.
- **Store the eigen-decomposition instead of the matrix.** Not recommended. The eigenvector frame is undefined for degenerate eigenvalues and numerically unstable for nearly degenerate ones, so `Q` and `Lambda` do not reconstruct `C` reproducibly. It also discards the physical interpretation of the native sigmas.
- **Fold the low-rank term into the dense block.** If `r` is small and `size_n` is at most 100, `U U^T` can be added into `cov_packed` at build time and the low-rank fields dropped. This is simpler but loses the ability to attribute the systematic, and it makes the block dense where it was structured.
