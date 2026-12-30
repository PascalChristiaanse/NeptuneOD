"""Statistical impact of each preprocessing correction, one row per correction.

The ingestion path applies a chain of corrections to every measurement before a
factory ever sees it: the timescale is brought to TDB, the coordinates are
reoriented into the pipeline's global frame, tangent-plane X/Y offsets are
projected back onto the sphere, and Gaia's astrometry is shifted onto the target's
centre of mass.  Each of those changes the numbers the fit consumes, and the
question this table answers is *by how much* - separately, so a correction that
matters cannot hide behind one that does not.

Two measurement modes
---------------------
``frame``
    The standard frame keeps **both** sides of the reorientation: ``first_value``
    / ``second_value`` are what the source said, ``ra_rad`` / ``dec_rad`` are
    after :func:`~orbitdet.preprocessing.frames.convert_standard_frame`.  The
    precession correction is therefore a subtraction, with no re-run.
``ledger``
    The corrections that are applied *in place* - the gnomonic inverse and the
    two Gaia corrections - leave no trace in the frame, because the frame is
    built from the already-corrected values.  They are recorded by
    ``scripts/write_correction_ledger.py``, which recomputes each vector from the
    same ephemerides the ingestion used and writes one row per observation and
    correction.

A correction that is not applied - because it is not wired into the pipeline, or
because no ledger was supplied - is reported as ``applied = False``, which the
``toggle`` formatter renders as ``--``.  That is deliberate: an absent correction
and a zero-effect correction are different facts, and a table that showed ``0``
for both would hide the difference.

Why the effect is additive
--------------------------
Every correction here is a shift of the measured direction, and the residual is
``observed - computed`` with ``computed`` independent of ``observed``.  So
``r_corrected = r_uncorrected + c``, and the effect of a correction on the
residuals is exactly ``-c``.  That is what makes ``delta_rms`` and ``delta_rho``
computable by subtraction rather than by re-running the pipeline once per
correction.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from orbitdet.analysis.access import ObservationAccess

logger = logging.getLogger(__name__)

__all__ = ["build_correction_impact_frame", "COLUMNS", "CORRECTIONS"]

#: Reporting units and the factor that converts radians into them.
_UNIT_FACTOR: dict[str, float] = {
    "rad": 1.0,
    "arcsec": np.rad2deg(1.0) * 3600.0,
    "mas": np.rad2deg(1.0) * 3600.0 * 1e3,
}

#: Columns the table derives, in output order.
COLUMNS: tuple[str, ...] = (
    "correction",
    "group",
    "scope",
    "applied",
    "n",
    "mean_first",
    "mean_second",
    "rms_first",
    "rms_second",
    "max_abs",
    "rho",
    "delta_rms",
    "delta_rho",
)

#: The corrections the table reports, in pipeline order.
#:
#: ``source`` says where the correction vector comes from: ``"frame"`` is derived
#: from the standard frame itself, ``"ledger"`` is read from the ledger written by
#: ``scripts/write_correction_ledger.py``, and ``None`` marks a correction that is
#: not applied at all and is therefore reported as a dash.
#:
#: ``by`` names the provenance column the correction is split on.  A correction
#: that applies to one equinox and not another must not be averaged across both:
#: precession moves a B1950 row by thousands of arcseconds and a J2000 row by
#: nothing, so a single mean would describe neither.
CORRECTIONS: tuple[dict, ...] = (
    {
        "key": "timescale",
        "label": "Timescale to TDB",
        "scope": "all",
        "source": None,
        "by": None,
    },
    {
        "key": "precession",
        "label": "Precession to J2000",
        "scope": "RA/Dec",
        "source": "frame",
        "by": "original_equinox",
    },
    {
        "key": "gnomonic",
        "label": "Gnomonic inverse",
        "scope": "X/Y",
        "source": "ledger",
        "by": "original_equinox",
    },
    {
        "key": "photocenter",
        "label": "Photocenter offset",
        "scope": "Gaia",
        "source": "ledger",
        "by": "data_source",
    },
    {
        "key": "light_deflection",
        "label": "Light deflection",
        "scope": "Gaia",
        "source": "ledger",
        "by": "data_source",
    },
    {
        "key": "aberration",
        "label": "Stellar aberration",
        "scope": "apparent",
        "source": None,
        "by": None,
    },
    {
        "key": "catalogue_tie",
        "label": "Catalogue tie",
        "scope": "reduced",
        "source": None,
        "by": None,
    },
    {
        "key": "refraction",
        "label": "Differential refraction",
        "scope": "ground",
        "source": None,
        "by": None,
    },
)


def _wrap(angle: np.ndarray) -> np.ndarray:
    """Wrap an angle into ``[-pi, pi)``."""
    return (np.asarray(angle, dtype="float64") + np.pi) % (2.0 * np.pi) - np.pi


def _finite(values: np.ndarray) -> np.ndarray:
    """Return the finite entries of *values*."""
    values = np.asarray(values, dtype="float64")
    return values[np.isfinite(values)]


def _rms(values: np.ndarray) -> float:
    """Root-mean-square of the finite entries, NaN when there are none."""
    finite = _finite(values)
    if finite.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(finite**2)))


def _mean(values: np.ndarray) -> float:
    """Mean of the finite entries, NaN when there are none."""
    finite = _finite(values)
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    """Pearson correlation of the finite pairs, NaN when it is undefined."""
    first = np.asarray(first, dtype="float64")
    second = np.asarray(second, dtype="float64")
    keep = np.isfinite(first) & np.isfinite(second)
    if keep.sum() < 2:
        return float("nan")
    a = first[keep]
    b = second[keep]
    if a.std() == 0.0 or b.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def build_correction_impact_frame(
    standard_frame: pd.DataFrame,
    ledger: pd.DataFrame | None = None,
    access: ObservationAccess | None = None,
    to_unit: str = "mas",
) -> pd.DataFrame:
    """Report the statistical effect of each preprocessing correction.

    Parameters
    ----------
    standard_frame : pd.DataFrame
        The standard frame the collection was built from.  Its ``first_value`` /
        ``second_value`` hold the source's own coordinates and ``ra_rad`` /
        ``dec_rad`` the reoriented ones, which is what makes the precession
        correction measurable without a re-run.
    ledger : pd.DataFrame, optional
        The correction ledger written by ``scripts/write_correction_ledger.py``:
        one row per ``(row_index, correction)`` with ``d_first_rad`` /
        ``d_second_rad``.  Without it the in-place corrections are reported as
        not applied rather than as zero.
    access : ObservationAccess, optional
        The joined access layer, used only for ``delta_rms`` and ``delta_rho``.
        Without it those two columns are NaN, because the residual statistics
        need residuals.
    to_unit : str
        Reporting unit for the shift columns: ``"mas"`` (default), ``"arcsec"``
        or ``"rad"``.

    Returns
    -------
    pd.DataFrame
        One row per correction and provenance group, with the columns listed in
        :data:`COLUMNS`.

    Raises
    ------
    ValueError
        If ``to_unit`` is unknown, or the frame lacks the columns the
        frame-derived correction needs.
    """
    if to_unit not in _UNIT_FACTOR:
        raise ValueError(f"Unknown unit '{to_unit}'; expected one of {sorted(_UNIT_FACTOR)}.")
    factor = _UNIT_FACTOR[to_unit]
    records: list[dict] = []

    for spec in CORRECTIONS:
        resolved = _vectors(spec, standard_frame, ledger)
        if resolved is None:
            records.append(_empty_record(spec))
            continue

        positions, vectors = resolved
        if vectors.size == 0:
            records.append(_empty_record(spec))
            continue

        for group, mask in _groups(spec, positions, standard_frame):
            records.append(
                _record(
                    spec,
                    group,
                    positions[mask],
                    vectors[mask],
                    factor,
                    access,
                )
            )

    return pd.DataFrame(records, columns=list(COLUMNS))


def _vectors(
    spec: dict,
    standard_frame: pd.DataFrame,
    ledger: pd.DataFrame | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(row_positions, (n, 2) correction)`` for one correction.

    ``None`` means the correction is not applied, or its vector is not
    recoverable from the artifacts the table was given.
    """
    source = spec.get("source")
    if source == "frame":
        return _frame_vectors(standard_frame)
    if source == "ledger":
        return _ledger_vectors(ledger, str(spec["key"]))
    return None


def _frame_vectors(standard_frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
    """Derive the reorientation correction from the standard frame.

    ``convert_standard_frame`` writes ``ra_rad`` / ``dec_rad`` and leaves
    ``first_value`` / ``second_value`` untouched, so the shift it applied is the
    difference of the two.  Only ``ra_dec`` rows are reoriented there; the
    tangent-plane rows are handled by the factory and appear in the ledger
    instead.
    """
    frame = standard_frame
    missing = [
        column
        for column in ("coordinate_kind", "first_value", "second_value", "ra_rad", "dec_rad")
        if column not in frame.columns
    ]
    if missing:
        raise ValueError(
            f"The standard frame lacks {missing}, so the reorientation correction "
            "cannot be derived from it."
        )

    kind = frame["coordinate_kind"].astype(str)
    keep = (
        (kind == "ra_dec")
        & frame["ra_rad"].notna().to_numpy()
        & frame["dec_rad"].notna().to_numpy()
        & frame["first_value"].notna().to_numpy()
        & frame["second_value"].notna().to_numpy()
    )
    positions = np.flatnonzero(keep)
    if positions.size == 0:
        return None

    first = frame["ra_rad"].to_numpy("float64")[positions]
    second = frame["dec_rad"].to_numpy("float64")[positions]
    delta_first = _wrap(first - frame["first_value"].to_numpy("float64")[positions])
    delta_second = second - frame["second_value"].to_numpy("float64")[positions]
    return positions, np.column_stack([delta_first, delta_second])


def _ledger_vectors(ledger: pd.DataFrame | None, key: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Read one correction's vectors from the ledger."""
    if ledger is None or ledger.empty:
        return None
    if "correction" not in ledger.columns:
        raise ValueError(
            "The ledger has no 'correction' column, so it cannot be split by correction."
        )
    rows = ledger[ledger["correction"].astype(str) == key]
    if rows.empty:
        return None
    positions = rows["row_index"].to_numpy("int64")
    vectors = rows[["d_first_rad", "d_second_rad"]].to_numpy("float64")
    return positions, vectors


def _residuals(access: ObservationAccess | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the two residual components, or ``None`` without an access layer."""
    if access is None:
        return None
    frame = access.frame
    columns = ("residual_first_rad", "residual_second_rad")
    if any(column not in frame.columns for column in columns):
        return None
    return (
        frame["residual_first_rad"].to_numpy("float64"),
        frame["residual_second_rad"].to_numpy("float64"),
    )


def _delta_statistics(
    positions: np.ndarray,
    vectors: np.ndarray,
    access: ObservationAccess | None,
) -> tuple[float, float]:
    """Return ``(delta_rms, delta_rho)`` from removing the correction.

    The correction was *added* to the measurement, so the uncorrected residual is
    the corrected one minus the correction.  Both statistics are pooled over
    every row, which is what makes them comparable across corrections that touch
    different subsets.
    """
    residuals = _residuals(access)
    if residuals is None:
        return float("nan"), float("nan")

    first, second = residuals
    if positions.size and positions.max() >= first.size:
        logger.warning(
            "The ledger names row %d but the residual frame holds %d rows; "
            "skipping the residual statistics.",
            int(positions.max()),
            first.size,
        )
        return float("nan"), float("nan")

    corrected_first = first.copy()
    corrected_second = second.copy()
    corrected_first[positions] -= vectors[:, 0]
    corrected_second[positions] -= vectors[:, 1]

    before = _rms(np.concatenate([first, second]))
    after = _rms(np.concatenate([corrected_first, corrected_second]))
    delta_rms = after - before

    rho_before = _correlation(first, second)
    rho_after = _correlation(corrected_first, corrected_second)
    delta_rho = rho_after - rho_before
    return delta_rms, delta_rho


def _empty_record(spec: dict) -> dict:
    """Return the row for a correction that is not applied."""
    return {
        "correction": str(spec["label"]),
        "group": "",
        "scope": str(spec["scope"]),
        "applied": False,
        "n": 0,
        "mean_first": float("nan"),
        "mean_second": float("nan"),
        "rms_first": float("nan"),
        "rms_second": float("nan"),
        "max_abs": float("nan"),
        "rho": float("nan"),
        "delta_rms": float("nan"),
        "delta_rho": float("nan"),
    }


def _groups(
    spec: dict, positions: np.ndarray, standard_frame: pd.DataFrame
) -> list[tuple[str, np.ndarray]]:
    """Split the corrected rows by the provenance column the correction is scoped on.

    A correction that applies to one equinox and not another must not be averaged
    across both.  Without a grouping column - or when the frame does not carry it
    - every row is one group.
    """
    column = spec.get("by")
    if not column or column not in standard_frame.columns:
        return [("", np.ones(positions.size, dtype=bool))]

    values = standard_frame[column].astype(str).to_numpy()[positions]
    return [(str(value), values == value) for value in pd.unique(values)]


def _record(
    spec: dict,
    group: str,
    positions: np.ndarray,
    vectors: np.ndarray,
    factor: float,
    access: ObservationAccess | None,
) -> dict:
    """Return the row for one correction and one provenance group."""
    first = vectors[:, 0] * factor
    second = vectors[:, 1] * factor
    magnitude = np.hypot(first, second)
    finite_magnitude = _finite(magnitude)

    delta_rms, delta_rho = _delta_statistics(positions, vectors, access)

    return {
        "correction": str(spec["label"]),
        "group": group,
        "scope": str(spec["scope"]),
        "applied": True,
        "n": int(positions.size),
        "mean_first": _mean(first),
        "mean_second": _mean(second),
        "rms_first": _rms(first),
        "rms_second": _rms(second),
        "max_abs": float(np.max(finite_magnitude)) if finite_magnitude.size else float("nan"),
        "rho": _correlation(first, second),
        "delta_rms": delta_rms * factor,
        "delta_rho": delta_rho,
    }
