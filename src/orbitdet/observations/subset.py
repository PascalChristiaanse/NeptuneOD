"""Subsetting an observation collection and its standard frame.

A collection is built once and then consumed by stages that each need a
different slice of it.  The post-fit residual figures are the case that matters:
the residual plotters draw every row of the collection they are given, so the
ground-based figure needs a collection holding the ground-based astrometry only.

Rebuilding that slice from the dataset configs would produce a *different*
collection - one that never saw the estimation's outlier rejection - so the
figures would draw the observations the fit discarded.  The slice therefore has
to come from the collection the fit actually used, which is what this module
takes.

The frame follows the collection
--------------------------------
A subset collection is useless without the frame that describes it: the analysis
layer joins the two through ``observation_set_index``.  The subset therefore
returns both, with the column remapped onto the subset's own set order, so
:class:`~orbitdet.analysis.ObservationAccess` joins them without a warning and
without a row left over.

Rows the collection no longer holds are dropped
-----------------------------------------------
A collection saved after outlier rejection no longer holds the rejected
observations, while the frame it was built from still describes them.  A subset
describes what the collection holds, so those rows are dropped rather than
carried along with no residual to plot.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import numpy as np
import pandas as pd
import tudatpy.estimation.observations as obs
from omegaconf import DictConfig

from orbitdet.preprocessing.schema import OBSERVATION_SET_INDEX_COLUMN

from .selection import Selection, compile_selection

logger = logging.getLogger(__name__)

__all__ = ["subset_observation_collection"]


def subset_observation_collection(
    collection: obs.ObservationCollection,
    standard_frame: pd.DataFrame,
    selection: Selection | str | Mapping | DictConfig | None = None,
) -> tuple[obs.ObservationCollection, pd.DataFrame]:
    """Take the slice of *collection* whose rows match *selection*.

    Parameters
    ----------
    collection : ObservationCollection
        The collection to slice.  A set whose observations are all selected is
        reused as it is, so its residuals and weights survive untouched; a set
        that is only partly selected is rebuilt from the selected epochs.
    standard_frame : pd.DataFrame
        The frame the collection was built from, carrying
        :data:`~orbitdet.preprocessing.schema.OBSERVATION_SET_INDEX_COLUMN`.
    selection : Selection | str | Mapping | DictConfig | None
        A row predicate over the standard frame, compiled by
        :func:`~orbitdet.observations.selection.compile_selection`.  ``None``
        selects every row the collection holds.

    Returns
    -------
    tuple[ObservationCollection, pd.DataFrame]
        The subset collection and its frame, with ``observation_set_index``
        remapped onto the subset's set order and the index reset.

    Raises
    ------
    ValueError
        If the frame carries no ``observation_set_index`` column, if the
        selection matches no observation the collection holds, or if a set
        cannot be matched back onto the frame.
    """
    frame = standard_frame.reset_index(drop=True)
    if OBSERVATION_SET_INDEX_COLUMN not in frame.columns:
        raise ValueError(
            f"The standard frame has no '{OBSERVATION_SET_INDEX_COLUMN}' column, so its "
            "rows cannot be traced to the collection's sets."
        )

    compiled = compile_selection(selection)
    selected_rows = compiled.mask(frame)

    set_index_values = pd.to_numeric(frame[OBSERVATION_SET_INDEX_COLUMN], errors="coerce").to_numpy(
        "float64"
    )
    frame_epochs = pd.to_numeric(frame["epoch_tdb"], errors="coerce").to_numpy("float64")

    kept_sets: list[obs.SingleObservationSet] = []
    remapped = np.full(len(frame), np.nan, dtype="float64")
    for old_index, observation_set in enumerate(collection.get_single_observation_sets()):
        positions = np.flatnonzero(set_index_values == float(old_index))
        if positions.size == 0:
            continue

        # The set's own observation order, resolved through the frame.  A row
        # the set no longer holds is simply absent here, which is what drops the
        # observations outlier rejection removed.
        rows = _match_rows_by_epoch(frame_epochs, positions, observation_set)
        if rows is None:
            raise ValueError(
                f"Observation set {old_index} ('{observation_set.observable_type}') "
                "could not be matched back onto the frame, so it cannot be subset."
            )

        kept = rows[selected_rows[rows]]
        if kept.size == 0:
            continue
        new_set = (
            observation_set
            if kept.size == rows.size
            else _filter_set_to_epochs(observation_set, rows, kept)
        )
        remapped[kept] = float(len(kept_sets))
        kept_sets.append(new_set)

    if not kept_sets:
        raise ValueError(
            f"The selection {compiled.description or '<all rows>'!r} matches no "
            "observation the collection holds."
        )

    # A row with no set index belongs to no set, so the subset cannot describe
    # it; ``remapped`` is NaN for it and drops it here.
    described = ~np.isnan(remapped)
    subset_frame = frame.loc[described].copy()
    subset_frame[OBSERVATION_SET_INDEX_COLUMN] = remapped[described]

    logger.info(
        "Subset %d of %d observation(s) in %d of %d set(s) with %r.",
        int(described.sum()),
        len(frame),
        len(kept_sets),
        len(collection.get_single_observation_sets()),
        compiled.description or "<all rows>",
    )
    return obs.ObservationCollection(kept_sets), subset_frame.reset_index(drop=True)


def _match_rows_by_epoch(
    frame_epochs: np.ndarray,
    positions: np.ndarray,
    observation_set: obs.SingleObservationSet,
) -> np.ndarray | None:
    """Map the set's observations to their frame rows, in the set's order.

    Imported lazily: :mod:`orbitdet.analysis` imports this package, so a
    module-level import would close the cycle.
    """
    from orbitdet.analysis.access import _match_rows_by_epoch as match

    return match(frame_epochs, positions, [float(t) for t in observation_set.observation_times])


def _filter_set_to_epochs(
    observation_set: obs.SingleObservationSet,
    rows: np.ndarray,
    kept: np.ndarray,
) -> obs.SingleObservationSet:
    """Return *observation_set* reduced to the observations at *kept* rows.

    ``rows`` are the frame rows the set was built from, in the set's observation
    order, and ``kept`` the subset of them to keep.  Tudat's
    ``create_filtered_observation_set`` only accepts a filter that *removes*
    epochs, so the complement is what gets filtered out.
    """
    from tudatpy.estimation.observations import observations_processing as obs_proc

    set_epochs = [float(t) for t in observation_set.observation_times]
    removed = np.flatnonzero(~np.isin(rows, kept))
    epoch_filter = obs_proc.observation_filter(
        obs_proc.ObservationFilterType.epochs_filtering,
        [set_epochs[index] for index in removed],
        filter_out=True,
        use_opposite_condition=False,
    )
    return obs.create_filtered_observation_set(observation_set, epoch_filter)
