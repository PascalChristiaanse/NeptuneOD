"""Global weight calibration from the reduced chi-squared.

A weighting scheme that assigns honest sigmas gives ``chi2 / nu ~ 1``.  A scheme
whose sigmas are off by a common factor ``s`` gives ``chi2 / nu ~ 1 / s^2``,
because scaling every weight by ``1 / s^2`` scales ``chi2`` by ``1 / s^2``.  The
factor that calibrates such a scheme is therefore

.. math::

    s = \\sqrt{\\chi^2 / \\nu}

and applying it once is enough: the refit's ``chi2 / nu`` is ``~1`` by
construction, so a second pass would only chase the change the refit itself
introduces.

This is the *global* calibration: one factor for every parameter of the scheme,
not one per axis.  A per-axis calibration would need one constraint per axis, and
a single ``chi2 / nu`` supplies only one.  Splitting it across axes would be an
arbitrary choice dressed up as a measurement, so the study does not make it.

The chi-squared is the exact quadratic form ``r^T W r`` over the scored rows,
taken from the estimator's own ``final_residuals``.  That matters for the Gaia
schemes: their weight matrices are block-diagonal within a transit, so a
componentwise ``sum (r / sigma)^2`` would ignore the intra-transit correlations
and report a different number.

The residuals are read from the output rather than from the collection's stored
residuals.  The collection the estimation stage saves carries the *pre-fit*
residuals, and writing the output's back onto it does not reliably reach every
set type, so the calibration scores the output directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from orbitdet.analysis.access import ObservationAccess
from orbitdet.analysis.statistics import chi2_from_matrix
from orbitdet.analysis.whitening import Whitening

if TYPE_CHECKING:  # pragma: no cover - import for annotations only
    from tudatpy.estimation import estimation_analysis as est_an
    from tudatpy.estimation import observations as obs

__all__ = [
    "calibration_factor",
    "chi2_and_dof",
    "chi2_by_set",
    "whitened_residuals",
    "whitened_residuals_for",
    "write_residuals",
]


def _positions_in_set(epochs: np.ndarray, set_epochs: np.ndarray) -> np.ndarray | None:
    """Map each frame epoch to its position in the set's observation order.

    The inverse of the access layer's join: it walks the set's epochs and takes
    the first unused frame row that matches, so a frame holding the same epoch
    twice maps its two rows to the set's two observations in the order both were
    built in.  ``None`` when a frame epoch has no matching set observation.
    """
    used = np.zeros(set_epochs.shape, dtype=bool)
    resolved: list[int] = []
    for epoch in epochs:
        close = np.isclose(set_epochs, float(epoch), rtol=1e-12, atol=1e-6)
        matches = np.flatnonzero(close & ~used)
        if matches.size == 0:
            return None
        position = int(matches[0])
        used[position] = True
        resolved.append(position)
    return np.asarray(resolved, dtype=int)


def write_residuals(
    observations: obs.ObservationCollection, output: est_an.EstimationOutput
) -> None:
    """Write the estimator's final residuals back onto every set of the collection.

    ``final_residuals`` is one flat vector in the estimator's observation order,
    two scalars per observation.  The sets are visited in that same order, so the
    vector is consumed positionally.
    """
    residuals = np.asarray(output.final_residuals, dtype=float).ravel()
    position = 0
    for observation_set in observations.get_single_observation_sets():
        n_observables = observation_set.number_of_observables
        block = residuals[position : position + 2 * n_observables]
        if block.size != 2 * n_observables:
            raise ValueError(
                f"final_residuals has {residuals.size} scalars, which does not cover "
                f"every observation set: set at position {position} needs "
                f"{2 * n_observables}."
            )
        observation_set.set_residuals(block.reshape(n_observables, 2))
        position += 2 * n_observables


def _residual_blocks(
    output: est_an.EstimationOutput, observations: obs.ObservationCollection
) -> list[np.ndarray]:
    """Slice ``final_residuals`` into one block per observation set.

    ``final_residuals`` is one flat vector in the estimator's observation order,
    two scalars per observation, and the sets are visited in that same order.
    """
    residuals = np.asarray(output.final_residuals, dtype=float).ravel()
    blocks: list[np.ndarray] = []
    position = 0
    for observation_set in observations.get_single_observation_sets():
        n_observables = observation_set.number_of_observables
        block = residuals[position : position + 2 * n_observables]
        if block.size != 2 * n_observables:
            raise ValueError(
                f"final_residuals has {residuals.size} scalars, which does not cover "
                f"every observation set: set at position {position} needs "
                f"{2 * n_observables}."
            )
        blocks.append(block)
        position += 2 * n_observables
    return blocks


def chi2_by_set(
    output: est_an.EstimationOutput,
    observations: obs.ObservationCollection,
    standard_frame: pd.DataFrame,
    *,
    select: str | None = None,
) -> tuple[dict[int, float], dict[int, int]]:
    """Return the exact chi-squared and the observation count per set.

    ``chi2`` is the exact ``r^T W r`` for each set, so a block-diagonal weight
    matrix contributes its correlations.  Splitting it per set is what lets a
    caller attribute the statistic to a source: a source is a group of sets, and
    the chi-squared of a group is the sum of its sets' values.

    Parameters
    ----------
    output : est_an.EstimationOutput
        The fit whose residuals are scored.
    observations : obs.ObservationCollection
        The filtered collection the fit was run against.  Its sets carry the
        applied weights.
    standard_frame : pd.DataFrame
        The frame the collection was built from, supplying the provenance
        columns ``select`` queries.
    select : str, optional
        A pandas query scoping the scored rows.  Defaults to every row.

    Returns
    -------
    tuple[dict[int, float], dict[int, int]]
        ``(chi2_by_set, n_by_set)``, keyed by the collection's set index.  A set
        with no scored row is absent from both.
    """
    write_residuals(observations, output)

    access = ObservationAccess.build(observations, standard_frame)
    frame = access.frame
    frame = frame.loc[~frame["rejected"].astype(bool)]
    if select:
        frame = frame.query(select)

    blocks = _residual_blocks(output, observations)

    chi2_per_set: dict[int, float] = {}
    n_per_set: dict[int, int] = {}
    for set_index in sorted(frame["set_index"].unique()):
        set_index = int(set_index)
        rows = frame.loc[frame["set_index"] == set_index]
        observation_set = access.observation_set(set_index)
        n_obs = observation_set.number_of_observables

        # The estimator's residuals cover the whole set; the scored rows are a
        # subset of it, so the rows outside the selection are blanked and
        # ``chi2_from_matrix`` drops them together with their rows and columns.
        # The scored rows are matched to the set's observations by epoch, which is
        # the same rule the access layer joins on - a rejected row is simply not
        # in the frame, so it is never matched and stays blank.
        residuals = blocks[set_index]
        if residuals.size != 2 * n_obs:
            continue
        set_epochs = np.array(
            [float(t) for t in observation_set.observation_times], dtype="float64"
        )
        scored_epochs = pd.to_numeric(rows["epoch_tdb"], errors="coerce").to_numpy("float64")
        matched = _positions_in_set(scored_epochs, set_epochs)
        if matched is None:
            raise ValueError(
                f"Set {set_index} could not be joined to the frame by epoch, so its "
                "chi-squared cannot be scoped to the selected rows."
            )
        keep = np.zeros(2 * n_obs, dtype=bool)
        keep[2 * matched] = True
        keep[2 * matched + 1] = True
        residuals = np.where(keep, residuals, np.nan)

        chi2_per_set[set_index] = chi2_from_matrix(residuals, access.weight_matrix(set_index))
        n_per_set[set_index] = len(rows)

    return chi2_per_set, n_per_set


def chi2_and_dof(
    output: est_an.EstimationOutput,
    observations: obs.ObservationCollection,
    standard_frame: pd.DataFrame,
    *,
    select: str | None = None,
) -> tuple[float, int]:
    """Return ``(chi2, dof)`` for the rows ``select`` scopes the collection to.

    ``chi2`` is the exact ``r^T W r`` per set, summed over the sets that hold a
    scored row, so a block-diagonal weight matrix contributes its correlations.
    ``dof`` is ``2 N - p`` with ``N`` the number of scored observations and ``p``
    the number of estimated parameters.

    Parameters
    ----------
    output : est_an.EstimationOutput
        The fit whose residuals are scored.
    observations : obs.ObservationCollection
        The filtered collection the fit was run against.  Its sets carry the
        applied weights.
    standard_frame : pd.DataFrame
        The frame the collection was built from, supplying the provenance
        columns ``select`` queries.
    select : str, optional
        A pandas query scoping the scored rows.  Defaults to every row.

    Returns
    -------
    tuple[float, int]
        The chi-squared and the degrees of freedom.
    """
    chi2_per_set, n_per_set = chi2_by_set(output, observations, standard_frame, select=select)

    n_parameters = int(np.asarray(output.final_parameters, dtype=float).size)
    return float(sum(chi2_per_set.values())), 2 * sum(n_per_set.values()) - n_parameters


def whitened_residuals(
    output: est_an.EstimationOutput,
    observations: obs.ObservationCollection,
    standard_frame: pd.DataFrame,
    *,
    select: str | None = None,
) -> np.ndarray:
    """Return the whitened residuals of the scored rows, in epoch order.

    The whitened residual is ``z = L^T r`` with ``L`` the Cholesky factor of the
    applied weight matrix (``W = L L^T``), so ``Cov(z) = I`` exactly and
    ``||z||^2`` is the set's chi-squared.  Dividing each component by its own
    marginal sigma instead leaves the cross-observation correlation in place, and
    any statistic built on that series - an autocorrelation, a Ljung-Box
    statistic - is then measuring the correlation the weighting scheme was
    designed to express rather than a property of the fit.

    The residuals are permuted into epoch order *before* whitening, so the
    returned vector is already ordered in time and a lag of one is the next
    observation.  Whitening is a linear transform, so permuting the input
    permutes the output consistently; the chi-squared is unchanged.

    Parameters
    ----------
    output : est_an.EstimationOutput
        The fit whose residuals are scored.
    observations : obs.ObservationCollection
        The filtered collection the fit was run against.  Its sets carry the
        applied weights.
    standard_frame : pd.DataFrame
        The frame the collection was built from, supplying the provenance
        columns ``select`` queries.
    select : str, optional
        A pandas query scoping the scored rows.  Defaults to every row.

    Returns
    -------
    np.ndarray
        The whitened residuals, one entry per independent constraint of the
        scored rows.  A rank-deficient set contributes only its constrained
        directions, which is the correct count of independent constraints.
    """
    pieces = _whitened_pieces(output, observations, standard_frame, select=select)
    if not pieces:
        return np.zeros(0, dtype="float64")

    # Sets are not necessarily disjoint in time or ordered by set index, so the
    # concatenation has to be sorted globally: the Ljung-Box statistic is only
    # meaningful on a series in epoch order.  The sort is stable and the pieces
    # are appended in set-index order, so observations sharing an epoch keep a
    # deterministic order - a handful of ground-based pairs do share one exactly.
    epochs = np.concatenate([piece[0] for piece in pieces])
    values = np.concatenate([piece[1] for piece in pieces])
    return values[np.argsort(epochs, kind="stable")]


def whitened_residuals_for(
    output: est_an.EstimationOutput,
    observations: obs.ObservationCollection,
    standard_frame: pd.DataFrame,
    rows: pd.Index,
    *,
    select: str | None = None,
) -> np.ndarray:
    """Return the whitened residuals of one group of rows, in epoch order.

    The per-group form of :func:`whitened_residuals`, for a caller that scores
    each group of the frame separately.  Whitening is the general normalization
    and dividing by the marginal sigma is its diagonal special case, so this is
    the only normalization a postfit statistic should use: a scheme whose weight
    matrix is correlated within a pass leaves that correlation in ``r / sigma``,
    and a Ljung-Box statistic built on the marginal series then measures the
    scheme's correlation structure rather than the fit.

    The group is whitened against its own sub-block of each set's weight matrix,
    which is well defined because the applied matrices are block-diagonal by set.
    A group that spans part of a set therefore still gets the correlations among
    the rows it holds.

    Parameters
    ----------
    output : est_an.EstimationOutput
        The fit whose residuals are scored.
    observations : obs.ObservationCollection
        The filtered collection the fit was run against.  Its sets carry the
        applied weights.
    standard_frame : pd.DataFrame
        The frame the collection was built from, supplying the provenance
        columns ``select`` queries.
    rows : pd.Index
        The frame rows of the group, as an index into the access layer's frame.
    select : str, optional
        A pandas query scoping the scored rows.  Defaults to every row.

    Returns
    -------
    np.ndarray
        The group's whitened residuals, one entry per independent constraint, in
        epoch order.  A rank-deficient set contributes only its constrained
        directions.
    """
    pieces = _whitened_pieces(output, observations, standard_frame, select=select, rows=rows)
    if not pieces:
        return np.zeros(0, dtype="float64")

    epochs = np.concatenate([piece[0] for piece in pieces])
    values = np.concatenate([piece[1] for piece in pieces])
    return values[np.argsort(epochs, kind="stable")]


def _whitened_pieces(
    output: est_an.EstimationOutput,
    observations: obs.ObservationCollection,
    standard_frame: pd.DataFrame,
    *,
    select: str | None = None,
    rows: pd.Index | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Whiten each scored set, returning one ``(epochs, values)`` piece per set.

    ``rows`` restricts the scored rows to one group of the frame; ``None`` scores
    every row the selection leaves.  The whitening is per set, so a group that
    spans several sets contributes one piece per set and the caller sorts the
    concatenation into epoch order.
    """
    write_residuals(observations, output)

    access = ObservationAccess.build(observations, standard_frame)
    frame = access.frame
    frame = frame.loc[~frame["rejected"].astype(bool)]
    if select:
        frame = frame.query(select)
    if rows is not None:
        frame = frame.loc[frame.index.intersection(rows)]

    blocks = _residual_blocks(output, observations)

    pieces: list[tuple[np.ndarray, np.ndarray]] = []
    for set_index in sorted(frame["set_index"].unique()):
        set_index = int(set_index)
        set_rows = frame.loc[frame["set_index"] == set_index]
        observation_set = access.observation_set(set_index)
        n_obs = observation_set.number_of_observables

        residuals = blocks[set_index]
        if residuals.size != 2 * n_obs:
            continue
        set_epochs = np.array(
            [float(t) for t in observation_set.observation_times], dtype="float64"
        )
        scored_epochs = pd.to_numeric(set_rows["epoch_tdb"], errors="coerce").to_numpy("float64")
        matched = _positions_in_set(scored_epochs, set_epochs)
        if matched is None:
            raise ValueError(
                f"Set {set_index} could not be joined to the frame by epoch, so its "
                "whitened residuals cannot be scoped to the selected rows."
            )

        # Drop the rows outside the selection from both the residuals and the
        # weight matrix, exactly as ``chi2_from_matrix`` does: keeping them as
        # zeros would let the whitening mix them back in.  ``keep`` is a mask over
        # set positions, so the survivors come out in ascending set order - which
        # is not the frame's order, because the access layer's join does not
        # preserve it.
        keep = np.zeros(2 * n_obs, dtype=bool)
        keep[2 * matched] = True
        keep[2 * matched + 1] = True
        residuals = residuals[keep]
        weight_matrix = access.weight_matrix(set_index)[np.ix_(keep, keep)]

        # Permute into epoch order before whitening.  Both components of an
        # observation share its epoch, so the sort is stable within a pair.  The
        # epochs are taken in the same set order the mask left the residuals in.
        epochs = np.repeat(set_epochs[np.sort(matched)], 2)
        order = np.argsort(epochs, kind="stable")
        residuals = residuals[order]
        weight_matrix = weight_matrix[np.ix_(order, order)]

        whitening = Whitening.from_weight_matrix(weight_matrix)
        whitened = whitening.apply(residuals)
        if whitened.size != epochs.size:
            raise ValueError(
                f"Set {set_index} has rank {whitening.rank} but {epochs.size} scored "
                "residuals, so its whitened entries cannot be placed in epoch order. "
                "A rank-deficient set has no per-observation whitened vector."
            )
        pieces.append((epochs, whitened))

    return pieces


def calibration_factor(
    output: est_an.EstimationOutput,
    observations: obs.ObservationCollection,
    standard_frame: pd.DataFrame,
    *,
    select: str | None = None,
) -> float:
    """Return the global sigma factor ``sqrt(chi2 / dof)`` for one fit.

    Parameters
    ----------
    output : est_an.EstimationOutput
        The fit whose residuals are scored.
    observations : obs.ObservationCollection
        The filtered collection the fit was run against.
    standard_frame : pd.DataFrame
        The frame the collection was built from.
    select : str, optional
        A pandas query scoping the scored rows.

    Returns
    -------
    float
        The factor to multiply every sigma of the scheme by.  ``1.0`` when the
        fit is already calibrated, ``nan`` when the degrees of freedom are not
        positive.
    """
    chi_squared, dof = chi2_and_dof(output, observations, standard_frame, select=select)
    if dof <= 0:
        return float("nan")
    return float(np.sqrt(chi_squared / dof))
