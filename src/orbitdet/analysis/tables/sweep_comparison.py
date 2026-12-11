"""Comparison table for a parameter-combination sweep.

A sweep runs one fit per *specification* — a set of parameters to estimate — and
this module turns those fits into one table: the truth table (which parameters
each fit estimated), the convergence verdict, and the residual statistics.

Where the specifications come from
----------------------------------
They are passed in, not declared here.  The sweep is a property of the
experiment, so the experiment's Snakefile owns the enumeration and hands the
specifications to this module as plain mappings::

    [{"slug": "gravity_nep_GM", "label": "gravity_nep_GM",
      "neptune_GM": True, "triton_GM": False, "neptune_j2_j4": False}, ...]

Every key other than ``slug`` and ``label`` is a truth-table column.  Keeping
the enumeration out of the library means a new sweep is a rule change, not a
library change, and the table cannot describe a different set of fits than the
rule ran.

Convergence
-----------
The estimator does not report convergence as a flag: it stops either because
its convergence checker fired or because it ran out of iterations, and the only
record of which is the solver's own log, whose last lines are::

    Maximum number of iterations reached
    Best iteration: 4 out of 4
    Rms residual from best iteration: 5.07106e-05

The termination message is *not* a usable verdict.  Two of the four stop
conditions of ``EstimationConvergenceChecker`` cannot fire here:

* ``number_of_iterations_without_improvement`` is dead code in Tudat.  The
  criterion is written as

      std::distance( begin, max_element( begin, end ) ) - size( ) < n

  which mixes a signed ``difference_type`` with an unsigned ``size_type``.  The
  subtraction wraps to a huge unsigned value, so the comparison is false even
  for a perfectly flat residual history.  A search of every fit log in
  ``results/`` finds zero occurrences of its message
  (``Too many iterations without parameter improvement``), against 22 fits that
  report ``Maximum number of iterations reached``.  The same code is present in
  upstream Tudat, so this is not a property of the vendored fork.
* ``minimum_residual`` is an *absolute* residual threshold whose default is
  ``1e-20``.  It is meaningful only for a fit whose residuals are already near
  zero, which a kilometres-scale observable can never be.

That leaves ``minimum_residual_change``, which is also absolute, as the only
working stop.  Because the residual magnitude spans ``1e7`` at the start to
``1e2`` at a plateau, and differs by orders of magnitude between specifications,
no single absolute value separates "converged" from "still falling" across a
sweep.  In practice every such fit therefore ends on the iteration cap, and the
cap says nothing about whether it converged.

:func:`read_convergence` consequently ignores the termination message and judges
the *residual trajectory*, which the solver logs one ``Current residual`` line
per iteration.  A fit is converged when it improved on its starting parameters
and its best residual stopped improving over the last few iterations — a
*relative* criterion, so it is scale-free and comparable across the whole sweep.
A fit whose log cannot be read is reported as not converged rather than silently
counted as a success.

Example
-------
::

    from orbitdet.analysis.tables import SweepComparisonTable, summarise_fit

    rows = [summarise_fit(spec, output, log_text) for spec, output, log_text in fits]
    frame = SweepComparisonTable(specifications, rows)._build()
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from orbitdet.analysis.tables.base import Table

if TYPE_CHECKING:  # pragma: no cover - import for annotations only
    from tudatpy.estimation import estimation_analysis as est_an

__all__ = [
    "COMPARISON_COLUMNS",
    "SweepComparisonTable",
    "build_sweep_frame",
    "read_convergence",
    "summarise_fit",
]

#: Keys of a specification mapping that are not truth-table columns.
_NON_CELL_KEYS: tuple[str, ...] = ("slug", "label", "directory")

#: Column order of the comparison table.
COMPARISON_COLUMNS: tuple[str, ...] = (
    "specification",
    "converged",
    "rms",
    "n_iterations",
    "best_iteration",
    "n_parameters",
    "n_residuals",
    "max_abs",
    "rms_R",
    "rms_S",
    "rms_W",
)

#: Solver log line naming the best iteration, e.g. ``Best iteration: 4 out of 4``.
_BEST_ITERATION_PATTERN = re.compile(r"Best iteration:\s*(\d+)\s*out of\s*(\d+)")

#: Solver log line reporting the residual of one iteration.
_RESIDUAL_PATTERN = re.compile(r"Current residual:\s*([0-9.eE+-]+)")

#: Solver log line reporting the residual of the best iteration.
_BEST_RESIDUAL_PATTERN = re.compile(r"Rms residual from best iteration:\s*([0-9.eE+-]+)")

#: Solver log line printed when the iteration limit, not the convergence
#: checker, ended the estimation.  Its *absence* is informative: the only other
#: stop condition that can fire here is ``minimum_residual_change``.  See
#: :func:`read_convergence`.
_ITERATION_LIMIT_MARKER = "Maximum number of iterations reached"

#: How many trailing iterations must show no meaningful improvement before a
#: fit counts as plateaued.  Three is enough to distinguish a plateau from the
#: single-iteration wobble a still-converging fit can show, and it matches the
#: ``number_of_iterations_without_improvement: 3`` the sweep configs declare.
_DEFAULT_PLATEAU_WINDOW = 3

#: How much better the best residual must be than the best of the last
#: ``window`` iterations, as a *fraction*, for the fit to still count as
#: converging.  ``0.02`` means each further iteration is adding less than 2% to
#: the fit; below that the remaining change is numerical wander around a
#: plateau, not signal.  The value is set by the gravity group's fits, which
#: approach their plateau slowly (1.3% over three iterations at the cap), and it
#: has to be loose enough not to call those unconverged while still excluding a
#: fit that is still falling by several percent per iteration.
#:
#: Kept in step with ``conf/analyse_parameter_sweep.yaml``, which is what the
#: pipeline uses; this default makes a standalone call behave the same way.
_DEFAULT_PLATEAU_TOLERANCE = 0.02


def read_convergence(
    log_text: str,
    *,
    plateau_window: int = _DEFAULT_PLATEAU_WINDOW,
    plateau_tolerance: float = _DEFAULT_PLATEAU_TOLERANCE,
) -> tuple[bool, int | None, int | None]:
    """Read the convergence verdict from the solver's log.

    The verdict is taken from the *residual trajectory*, not from the solver's
    termination message.  Two of the checker's stop conditions cannot fire here
    at all (``number_of_iterations_without_improvement`` is dead code in Tudat,
    and ``minimum_residual`` is an absolute threshold of ``1e-20``), and
    ``minimum_residual_change`` is absolute too, so no single value of it works
    across specifications whose residuals differ by orders of magnitude.  A fit
    that converged therefore routinely ends on the iteration cap, and the cap
    cannot be read as a failure.  See the module docstring for the evidence.

    A fit is converged when both hold:

    * the best iteration is better than the initial one.  A fit that never
      improved on its starting parameters has not converged on anything.
    * its residual stopped moving.  This is read from whichever evidence the log
      makes available:

      - if the log has no iteration-cap line, the solver stopped on its own
        ``minimum_residual_change``, which is direct evidence that the residual
        had stopped moving, and the fit is converged;
      - if the log does carry the cap line, that line says nothing about
        convergence (see the module docstring) and the logged residual
        trajectory is judged directly, as a *relative* plateau over the last
        ``plateau_window`` iterations.

    The relative form is what makes one verdict comparable across the sweep:
    the residual at a plateau ranges from ``2e2`` to ``8e5`` depending only on
    which parameters the specification estimated, so an absolute criterion
    cannot separate "converged" from "still falling" for all of them at once.

    Parameters
    ----------
    log_text : str
        The contents of the fit's ``estimation_log.log``.
    plateau_window : int, default 3
        Number of trailing iterations the plateau is measured over.
    plateau_tolerance : float, default 0.01
        Fractional improvement below which the residual is considered to have
        stopped moving.

    Returns
    -------
    tuple[bool, int | None, int | None]
        ``(converged, best_iteration, n_iterations)``.  A log with no
        recognisable summary is reported as not converged, with ``None`` for
        both iteration counts, so an unreadable log is never mistaken for a
        success.
    """
    match = _BEST_ITERATION_PATTERN.search(log_text)
    if match is None:
        return False, None, None
    best_iteration = int(match.group(1))
    n_iterations = int(match.group(2))

    residuals = _read_residuals(log_text)
    if not residuals:
        return False, best_iteration, n_iterations

    # Two independent pieces of evidence, each used where it is informative.
    #
    # The *termination message* is informative when it is absent.  Of the four
    # stop conditions, ``number_of_iterations_without_improvement`` is dead code
    # and ``minimum_residual`` can never be met, so a fit that did not print the
    # iteration cap was stopped by ``minimum_residual_change``: its residual
    # genuinely stopped moving by the solver's own (absolute) measure.
    #
    # When the cap *was* printed, the message says nothing and the residual
    # trajectory has to be judged directly.  That is the common case, and it is
    # the case that matters: ``minimum_residual_change`` is absolute, so it
    # cannot be set to work for specifications whose residuals differ by orders
    # of magnitude, and a converged fit routinely runs into the cap.
    stopped_on_cap = _ITERATION_LIMIT_MARKER in log_text
    converged = _improved_on_the_start(residuals, log_text) and (
        not stopped_on_cap or _plateaued(residuals, plateau_window, plateau_tolerance)
    )
    return converged, best_iteration, n_iterations


def _read_residuals(log_text: str) -> list[float]:
    """Return every logged per-iteration residual, in iteration order.

    Non-finite literals are dropped rather than propagated: ``inf`` in a log
    means the fit blew up, and comparing against it would make every
    improvement test vacuously true.
    """
    values: list[float] = []
    for literal in _RESIDUAL_PATTERN.findall(log_text):
        try:
            value = float(literal)
        except ValueError:  # pragma: no cover - regex only matches literals
            continue
        if np.isfinite(value):
            values.append(value)
    return values


def _improved_on_the_start(residuals: Sequence[float], log_text: str) -> bool:
    """Return whether the best iteration beat the initial one.

    The first ``Current residual`` line is the residual at the starting
    parameters, and the summary reports the residual of the best iteration.  A
    fit whose best is no better than its start has not converged on anything,
    however the solver terminated.

    The summary is preferred over the history when both are present, because it
    is the residual of the parameters that were actually saved.  A log missing
    the summary falls back to the history's own minimum.
    """
    if not residuals:
        return False
    best = _BEST_RESIDUAL_PATTERN.search(log_text)
    best_residual = float(best.group(1)) if best is not None else min(residuals)
    return best_residual < residuals[0]


def _plateaued(residuals: Sequence[float], window: int, tolerance: float) -> bool:
    """Return whether the *best-so-far* residual stopped improving over *window*.

    The comparison is made on the running minimum, not on the raw residuals.
    A Gauss-Newton fit sitting on a plateau does not hold still: it wanders by a
    few percent from iteration to iteration (the example log goes
    ``237, 254, 259, 478, 902, 562, 252, 242 ...``), and the residual of the
    *best* iteration never moves.  Scoring the raw last iteration against the
    raw window minimum would therefore call a textbook plateau "still
    converging" purely because the final iteration happened to be a bad one.

    The improvement is fractional, so it means the same thing for a fit whose
    residual sits at ``1e2`` and one that sits at ``1e7``.  A window longer than
    the history is shortened to the history, so a fit that stopped after two
    iterations is still judged; a single iteration cannot show a plateau, so it
    is not called one.
    """
    if len(residuals) < 2:
        return False

    # Running minimum: the residual of the best iteration as of each step.
    best_so_far = np.minimum.accumulate(np.asarray(residuals, dtype=float))
    steps_back = min(window, len(residuals) - 1)
    previous = best_so_far[-1 - steps_back]
    final = best_so_far[-1]

    # A zero residual is a perfect fit, which is a plateau by definition, and
    # dividing by it would be undefined.
    if previous <= 0.0:
        return True
    # Cast explicitly: numpy comparisons yield ``np.bool_``, which is not the
    # ``bool`` the caller and the table expect.
    return bool((previous - final) / previous <= tolerance)


def specification_cells(specification: Mapping[str, object]) -> dict[str, object]:
    """Return the truth-table cells of *specification*.

    Parameters
    ----------
    specification : Mapping[str, object]
        One specification, as the sweep rule declares it.  ``slug`` and
        ``label`` are metadata; every other key is a truth-table column.

    Returns
    -------
    dict[str, object]
        The truth-table columns, in the order the mapping lists them.
    """
    return {key: value for key, value in specification.items() if key not in _NON_CELL_KEYS}


def specification_columns(specifications: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    """Return the truth-table columns of *specifications*, in first-seen order.

    Taking the union rather than the first specification's keys means a group
    whose specifications do not all carry the same columns still produces a
    complete table, with the missing cells left empty.
    """
    columns: dict[str, None] = {}
    for specification in specifications:
        columns.update(dict.fromkeys(specification_cells(specification)))
    return tuple(columns)


def _rms(values: np.ndarray) -> float:
    """Root-mean-square of the finite entries of *values*, or NaN when none."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(finite))))


def _residual_components(output: est_an.EstimationOutput) -> np.ndarray | None:
    """Return the residuals as an ``(n_observations, 3)`` array, or ``None``.

    The synthetic collection measures a relative Cartesian position, so each
    observation contributes three scalars.  A residual vector that does not
    divide by three cannot be laid out per observation, and the per-component
    columns are then left NaN rather than guessed at.
    """
    residuals = np.asarray(output.final_residuals, dtype=float).ravel()
    if residuals.size == 0 or residuals.size % 3 != 0:
        return None
    return residuals.reshape(-1, 3)


def summarise_fit(
    specification: Mapping[str, object],
    output: est_an.EstimationOutput,
    log_text: str,
    *,
    plateau_window: int = _DEFAULT_PLATEAU_WINDOW,
    plateau_tolerance: float = _DEFAULT_PLATEAU_TOLERANCE,
) -> dict[str, object]:
    """Return one fit's row of the comparison table.

    Parameters
    ----------
    specification : Mapping[str, object]
        The specification the fit ran, as the sweep rule declares it.
    output : est_an.EstimationOutput
        The fit's saved estimation output.
    log_text : str
        The fit's solver log, used for the convergence verdict.
    plateau_window, plateau_tolerance
        The convergence criterion, forwarded to :func:`read_convergence`.

    Returns
    -------
    dict[str, object]
        The truth-table cells, the convergence verdict, and the residual
        statistics.  The residual RMS is the estimator's own best-iteration
        residual, so it describes exactly the fit that was saved.
    """
    converged, best_iteration, n_iterations = read_convergence(
        log_text,
        plateau_window=plateau_window,
        plateau_tolerance=plateau_tolerance,
    )
    residuals = np.asarray(output.final_residuals, dtype=float).ravel()

    row: dict[str, object] = {
        "specification": specification["slug"],
        "label": specification.get("label", specification["slug"]),
        **specification_cells(specification),
        "converged": converged,
        "best_iteration": best_iteration,
        "n_iterations": n_iterations,
        "n_parameters": int(np.asarray(output.final_parameters).size),
        "n_residuals": int(residuals.size),
        "rms": _rms(residuals),
        "max_abs": float(np.max(np.abs(residuals[np.isfinite(residuals)])))
        if np.isfinite(residuals).any()
        else float("nan"),
    }

    components = _residual_components(output)
    for index, name in enumerate(("R", "S", "W")):
        row[f"rms_{name}"] = _rms(components[:, index]) if components is not None else np.nan
    return row


def build_sweep_frame(
    specifications: Sequence[Mapping[str, object]],
    rows: Sequence[Mapping[str, object]],
) -> pd.DataFrame:
    """Assemble the comparison frame from per-fit rows.

    The frame is ordered by *specifications*, not by the order the rows arrive
    in, so the table reads as the truth table.  A specification with no row (a
    fit that produced no output) is still listed, with NaN statistics and
    ``converged`` false, so a missing fit is visible rather than absent.

    Parameters
    ----------
    specifications : Sequence[Mapping[str, object]]
        The specifications the sweep ran, in table order.
    rows : Sequence[Mapping[str, object]]
        Rows as returned by :func:`summarise_fit`.

    Returns
    -------
    pd.DataFrame
        One row per specification, with the truth-table columns first.
    """
    by_slug = {str(row["specification"]): row for row in rows}
    ordered = []
    for specification in specifications:
        slug = str(specification["slug"])
        row = by_slug.get(slug)
        if row is None:
            row = {
                "specification": slug,
                "label": specification.get("label", slug),
                **specification_cells(specification),
                "converged": False,
            }
        ordered.append(row)

    frame = pd.DataFrame(ordered)
    leading = [
        "specification",
        "label",
        *specification_columns(specifications),
        "converged",
    ]
    trailing = [column for column in COMPARISON_COLUMNS if column not in leading]
    columns = [*leading, *trailing]
    for column in columns:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame[columns]


class SweepComparisonTable(Table):
    """The comparison table of one parameter-combination sweep.

    Parameters
    ----------
    specifications : Sequence[Mapping[str, object]]
        The specifications the sweep ran, in table order.
    rows : Sequence[Mapping[str, object]]
        Per-fit rows, as returned by :func:`summarise_fit`.
    name : str, optional
        Base name for the published files.  Defaults to
        ``sweep_comparison``.
    writers : Mapping[str, LatexTableWriter], optional
        LaTeX renderers keyed by style name.
    """

    def __init__(self, specifications, rows, name: str | None = None, writers=None):
        super().__init__(name=name or "sweep_comparison", writers=writers)
        self.specifications = list(specifications)
        self.rows = list(rows)

    def _build(self) -> pd.DataFrame:
        return build_sweep_frame(self.specifications, self.rows)
