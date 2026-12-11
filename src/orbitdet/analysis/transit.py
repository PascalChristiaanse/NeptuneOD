"""Transit-level decomposition of scan-frame residual scatter.

Gaia samples a source several times within one *transit* (the crossing of the
focal plane), and revisits it in later transits.  That structure splits the
residual scatter into two parts:

``random``
    The scatter *within* a transit, where the observing geometry is essentially
    fixed.  Estimating it as the pooled RMS of the residuals about each transit's
    own mean captures the per-crossing noise without contamination from slow
    (transit-to-transit) errors.

``systematic``
    The scatter *between* transits.  Each transit's mean is a low-noise estimate
    of that transit's systematic offset, so the spread of the transit means is the
    systematic error.

The two are computed in the Gaia scan frame (along-scan ``AL`` / across-scan
``AC``), which is where Gaia's errors are physically defined: ``AL`` is the
precise direction, ``AC`` is coarse.  Mixing the two into RA/Dec would average a
sub-mas axis with a ~mas axis and hide the structure.

This module holds the pure computation, so both the figure
(:class:`orbitdet.visualization.gaia_transit_errors.GaiaTransitErrorComponents`)
and the table
(:class:`orbitdet.analysis.tables.gaia_transit_error_components.GaiaTransitErrorComponentsTable`)
read the same numbers.  It lives in ``analysis`` rather than ``visualization``
because the table layer must not import the plotting layer; the visualization
module re-exports these names so existing imports keep working.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "DEFAULT_TRANSIT_GAP_SECONDS",
    "TransitErrorComponents",
    "compute_transit_error_components",
]

#: Default transit gap (seconds).  Within a transit the samples span tens of
#: seconds; successive transits of the same source are separated by at least a
#: Gaia rotation (~106 min).  30 minutes sits safely between the two.
DEFAULT_TRANSIT_GAP_SECONDS = 1800.0


@dataclass
class TransitErrorComponents:
    """Result of :func:`compute_transit_error_components`.

    All angular quantities are in radians and ``backend`` order (sorted by
    epoch).  ``transit_*`` arrays are per transit; the rest are per observation.
    """

    #: Observation epochs (seconds since J2000 TDB), sorted.
    epochs: np.ndarray
    #: Along-scan residual per observation (radians).
    al: np.ndarray
    #: Across-scan residual per observation (radians).
    ac: np.ndarray
    #: Integer transit label per observation (0, 0, ..., 1, 1, ...).
    transit_id: np.ndarray
    #: Mean epoch of each transit (seconds since J2000 TDB).
    transit_epoch: np.ndarray
    #: Mean along-scan residual of each transit (radians).
    transit_mean_al: np.ndarray
    #: Mean across-scan residual of each transit (radians).
    transit_mean_ac: np.ndarray
    #: Number of observations in each transit.
    transit_count: np.ndarray
    #: Pooled within-transit 1σ (random) along-scan error (radians); NaN if
    #: undefined (no transit has more than one observation).
    random_sigma_al: float
    #: Pooled within-transit 1σ (random) across-scan error (radians).
    random_sigma_ac: float
    #: Spread (sample std) of the transit means (systematic) along-scan (radians);
    #: NaN if fewer than two transits.
    systematic_sigma_al: float
    #: Spread (sample std) of the transit means (systematic) across-scan (radians).
    systematic_sigma_ac: float


def _transit_labels(epochs: np.ndarray, gap_seconds: float) -> np.ndarray:
    """Label observations with a transit index, splitting on epoch gaps.

    A new transit starts wherever consecutive epochs differ by more than
    ``gap_seconds``.  ``epochs`` must be sorted ascending.
    """
    if epochs.size == 0:
        return np.zeros(0, dtype=int)
    if epoch_sorted_violation := np.any(np.diff(epochs) < 0):
        raise ValueError(
            f"epochs must be sorted ascending; found a decrease ({epoch_sorted_violation})."
        )
    starts = np.concatenate([[False], np.diff(epochs) > gap_seconds])
    return np.cumsum(starts).astype(int)


def compute_transit_error_components(
    epochs: np.ndarray,
    al: np.ndarray,
    ac: np.ndarray,
    gap_seconds: float = DEFAULT_TRANSIT_GAP_SECONDS,
) -> TransitErrorComponents:
    """Split scan-frame residual scatter into random and systematic components.

    The observations are grouped into transits by epoch gaps (see
    :func:`_transit_labels`).  Then:

    * **random** (within transit) — pooled RMS of the residuals about each
      transit's own mean, ``sqrt( Σ_j Σ_i (x_ij − x̄_j)² / (N − M) )`` for ``M``
      transits and ``N`` observations.  Undefined (NaN) when no transit has more
      than one observation.
    * **systematic** (between transits) — sample standard deviation of the ``M``
      transit means.  Undefined (NaN) with fewer than two transits.

    Non-finite epochs or residuals are dropped, and the survivors are sorted by
    epoch so the transit labels are well defined.

    Args:
        epochs: Observation epochs (seconds since J2000 TDB).
        al: Along-scan residual per observation (radians).
        ac: Across-scan residual per observation (radians).
        gap_seconds: Epoch gap above which a new transit starts.

    Returns:
        A :class:`TransitErrorComponents`.

    Raises:
        ValueError: If the three inputs do not have matching lengths.
    """
    epochs = np.asarray(epochs, dtype=float)
    al = np.asarray(al, dtype=float)
    ac = np.asarray(ac, dtype=float)
    if not (epochs.size == al.size == ac.size):
        raise ValueError(
            f"epochs, al and ac must have matching lengths, got "
            f"{epochs.size}, {al.size}, {ac.size}."
        )

    finite = np.isfinite(epochs) & np.isfinite(al) & np.isfinite(ac)
    epochs, al, ac = epochs[finite], al[finite], ac[finite]

    order = np.argsort(epochs, kind="stable")
    epochs, al, ac = epochs[order], al[order], ac[order]

    n = epochs.size
    if n == 0:
        return TransitErrorComponents(
            epochs=epochs,
            al=al,
            ac=ac,
            transit_id=np.zeros(0, dtype=int),
            transit_epoch=np.zeros(0),
            transit_mean_al=np.zeros(0),
            transit_mean_ac=np.zeros(0),
            transit_count=np.zeros(0, dtype=int),
            random_sigma_al=float("nan"),
            random_sigma_ac=float("nan"),
            systematic_sigma_al=float("nan"),
            systematic_sigma_ac=float("nan"),
        )

    transit_id = _transit_labels(epochs, gap_seconds)
    m = int(transit_id[-1]) + 1

    transit_epoch = np.empty(m, dtype=float)
    transit_mean_al = np.empty(m, dtype=float)
    transit_mean_ac = np.empty(m, dtype=float)
    transit_count = np.empty(m, dtype=int)
    for j in range(m):
        segment = transit_id == j
        transit_count[j] = int(segment.sum())
        transit_epoch[j] = float(epochs[segment].mean())
        transit_mean_al[j] = float(al[segment].mean())
        transit_mean_ac[j] = float(ac[segment].mean())

    # Random: pooled within-transit variance (dof = N - M).
    within_al = al - transit_mean_al[transit_id]
    within_ac = ac - transit_mean_ac[transit_id]
    dof = n - m
    if dof > 0:
        random_sigma_al = float(np.sqrt(np.sum(within_al**2) / dof))
        random_sigma_ac = float(np.sqrt(np.sum(within_ac**2) / dof))
    else:
        random_sigma_al = float("nan")
        random_sigma_ac = float("nan")

    # Systematic: spread of the transit means.
    if m > 1:
        systematic_sigma_al = float(np.std(transit_mean_al, ddof=1))
        systematic_sigma_ac = float(np.std(transit_mean_ac, ddof=1))
    else:
        systematic_sigma_al = float("nan")
        systematic_sigma_ac = float("nan")

    return TransitErrorComponents(
        epochs=epochs,
        al=al,
        ac=ac,
        transit_id=transit_id,
        transit_epoch=transit_epoch,
        transit_mean_al=transit_mean_al,
        transit_mean_ac=transit_mean_ac,
        transit_count=transit_count,
        random_sigma_al=random_sigma_al,
        random_sigma_ac=random_sigma_ac,
        systematic_sigma_al=systematic_sigma_al,
        systematic_sigma_ac=systematic_sigma_ac,
    )
