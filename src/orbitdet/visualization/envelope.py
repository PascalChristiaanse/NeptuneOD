"""Moving-window extrema for decimating dense, oscillating series.

A quantity that oscillates many times per pixel cannot be drawn as a line: the
oscillation aliases into a solid band, and that band hides every series drawn
under it.  Reducing each window to its minimum and maximum keeps the
information a reader can use - how large the quantity gets, and when - without
the aliasing.

The reduction is a tumbling window, not a sliding one: the samples are binned
into consecutive windows of a fixed width and each window contributes one
point.  That is enough for decimation, and it is linear in the number of
samples rather than in the number of samples times the window width.

This is the reduction the true-to-formal error ratio uses, generalised so every
plotter can share it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from orbitdet.visualization.base import _cfg_get

__all__ = [
    "SECONDS_PER_DAY",
    "envelope_window_seconds",
    "moving_window_extrema",
    "moving_window_max",
]

#: Seconds in a day, for configs that quote the window in days.
SECONDS_PER_DAY = 86400.0


def _as_series_list(series: np.ndarray | Sequence[np.ndarray]) -> list[np.ndarray]:
    """Normalise *series* to a list of one-dimensional float arrays."""
    if isinstance(series, np.ndarray):
        if series.ndim == 1:
            return [np.asarray(series, dtype=float)]
        if series.ndim == 2:
            return [np.asarray(series[:, column], dtype=float) for column in range(series.shape[1])]
        raise ValueError(f"series must be 1D or 2D, got shape {series.shape}.")

    return [np.asarray(values, dtype=float) for values in series]


def moving_window_extrema(
    epochs: np.ndarray,
    series: np.ndarray | Sequence[np.ndarray],
    window_seconds: float,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Reduce each series to its extrema over fixed time windows.

    Parameters
    ----------
    epochs : np.ndarray
        Sample epochs in seconds since J2000, ascending.
    series : np.ndarray or sequence of np.ndarray
        The series to reduce, each the same length as ``epochs``.  A 2D array
        is treated as one series per column.
    window_seconds : float
        Window width in seconds.  Must be positive.

    Returns
    -------
    tuple
        ``(centres, lows, highs)`` where ``centres`` is in seconds since J2000
        and ``lows``/``highs`` are lists with one array per input series.  NaN
        samples are ignored, so a window whose samples are all undefined yields
        NaN rather than a spurious zero.

    Raises
    ------
    ValueError
        If ``window_seconds`` is not positive, ``epochs`` is not
        one-dimensional, or a series does not match the length of ``epochs``.
    """
    if window_seconds <= 0.0:
        raise ValueError(f"window_seconds must be positive, got {window_seconds}.")

    epochs = np.asarray(epochs, dtype=float)
    if epochs.ndim != 1:
        raise ValueError(f"epochs must be one-dimensional, got shape {epochs.shape}.")

    series = _as_series_list(series)
    for values in series:
        if values.shape != epochs.shape:
            raise ValueError(
                f"Series shape {values.shape} does not match epochs shape {epochs.shape}."
            )

    if epochs.size == 0:
        empty = np.empty(0)
        return empty, [empty.copy() for _ in series], [empty.copy() for _ in series]

    # A non-finite epoch has no window, and casting NaN to int would silently
    # place it in an arbitrary bin.  Drop those samples from every series at
    # once so the arrays stay aligned.
    usable = np.isfinite(epochs)
    if not usable.all():
        epochs = epochs[usable]
        series = [values[usable] for values in series]
        if epochs.size == 0:
            empty = np.empty(0)
            return empty, [empty.copy() for _ in series], [empty.copy() for _ in series]

    # Bin index per sample, relative to the first epoch, so the windows tile the
    # arc without depending on an absolute calendar boundary.
    bins = np.floor((epochs - epochs[0]) / window_seconds).astype(int)
    unique_bins = np.unique(bins)

    centres = np.empty(unique_bins.size)
    lows = [np.full(unique_bins.size, np.nan) for _ in series]
    highs = [np.full(unique_bins.size, np.nan) for _ in series]

    for position, bin_index in enumerate(unique_bins):
        mask = bins == bin_index
        centres[position] = epochs[mask].mean()
        for index, values in enumerate(series):
            window = values[mask]
            finite = window[np.isfinite(window)]
            if finite.size:
                lows[index][position] = finite.min()
                highs[index][position] = finite.max()

    return centres, lows, highs


def moving_window_max(
    epochs: np.ndarray,
    series: np.ndarray | Sequence[np.ndarray],
    window_seconds: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return the window-centre epochs and the upper envelope of each series.

    This is the reduction a signed oscillation needs when only its amplitude
    matters: the maximum of each window is the peak of that cycle, so the dense
    band collapses to one point per window without losing the peak.

    Parameters
    ----------
    epochs : np.ndarray
        Sample epochs in seconds since J2000, ascending.
    series : np.ndarray or sequence of np.ndarray
        The series to reduce, each the same length as ``epochs``.
    window_seconds : float
        Window width in seconds.  Must be positive.

    Returns
    -------
    tuple
        ``(centres, highs)``, both in the units of the inputs.
    """
    centres, _, highs = moving_window_extrema(epochs, series, window_seconds)
    return centres, highs


def envelope_window_seconds(plot_cfg, *, default=None) -> float | None:
    """Resolve the moving-window width from a figure config.

    Reads ``styling.envelope_days``.  Returns *default* when the key is unset,
    which means "plot every sample".  A non-positive window is a config error.

    Parameters
    ----------
    plot_cfg : DictConfig
        The figure's own configuration block.
    default : float or None, optional
        Value returned when the config names no window.

    Returns
    -------
    float or None
        The window width in seconds, or *default*.

    Raises
    ------
    ValueError
        If ``styling.envelope_days`` is not positive.
    """
    days = _cfg_get(plot_cfg, "styling", "envelope_days", default=None)
    if days is None:
        return default
    days = float(days)
    if days <= 0.0:
        raise ValueError(f"styling.envelope_days must be positive, got {days}.")
    return days * SECONDS_PER_DAY
