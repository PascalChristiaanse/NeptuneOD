"""Record and detect estimation fits that diverged instead of converging.

A least-squares fit can fail in a way that is a property of the problem rather
than a bug in the pipeline.  When two estimated parameters are not separately
observable, the normal matrix is singular, the Gauss-Newton step explodes, and
propagating the resulting parameters produces a non-finite state.  TudatPy then
raises from deep inside the estimator, and the fit leaves no artifact behind.

Such a fit is still a *result*: it says the parameter set is not estimable from
these observations.  This module records that verdict in a JSON sidecar next to
where the artifact would have been, so the pipeline can carry on and the
analysis can report the fit as diverged rather than as missing.

The sidecar is ``estimation_diverged.json``.  Its presence means "this fit
diverged"; its absence means "this fit produced an artifact".  Consumers check
for it before loading the ``.tudat`` file, because a diverged fit leaves only a
zero-byte placeholder there - Snakemake requires the outputs a rule declares to
exist, so the rule marks them ``touch()`` and the placeholder is what it
creates.

Example
-------
::

    from orbitdet.estimation.divergence import (
        read_divergence_report,
        write_divergence_report,
    )

    try:
        output = estimator.perform_estimation(estimation_input)
    except Exception as error:
        write_divergence_report(output_dir, error, log_text=log_text)
    else:
        report = read_divergence_report(output_dir)   # None
"""

from __future__ import annotations

import json
import logging
import re
import traceback
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = [
    "DIVERGENCE_FILENAME",
    "DIVERGENCE_MARKERS",
    "divergence_report_path",
    "is_divergence",
    "read_divergence_report",
    "summarise_solver_log",
    "write_divergence_report",
]

#: Name of the sidecar written next to a fit that diverged.
DIVERGENCE_FILENAME = "estimation_diverged.json"

#: Solver log lines that only a runaway fit produces.
#:
#: A fit whose parameters are not separately observable drives the Gauss-Newton
#: step to absurd values, and propagating those parameters produces a
#: non-finite state.  The propagator says so, and the estimator then fails on
#: the first observation it cannot evaluate.  These markers are what separates
#: that failure from a genuine bug: a missing kernel or a malformed observation
#: model fails *before* the parameters ever move, so it prints none of them.
DIVERGENCE_MARKERS: tuple[str, ...] = (
    "State vector contains Inf",
    "State vector contains NaN",
    "propagation terminated at",
)

#: Solver log line reporting the residual of one iteration.
_RESIDUAL_PATTERN = re.compile(r"Current residual:\s*([-+0-9.eE]+)")

#: Solver log line reporting the parameter update of one iteration.  The solver
#: prints the numbers immediately after the label, with no separating space when
#: the first number is negative (``Parameter update-5.7e+11 ...``).
_UPDATE_PATTERN = re.compile(r"Parameter update\s*(.+)$", re.MULTILINE)

#: Solver log line warning about the conditioning of the normal matrix.
_CONDITION_PATTERN = re.compile(r"condition number is\s*([-+0-9.eE]+)")

#: A floating-point literal, as the solver prints them.
_NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def divergence_report_path(directory: str | Path) -> Path:
    """Return the sidecar path for the fit run in *directory*.

    Parameters
    ----------
    directory : str | Path
        The fit's Hydra run directory.

    Returns
    -------
    Path
        ``<directory>/estimation_diverged.json``, whether or not it exists.
    """
    return Path(directory) / DIVERGENCE_FILENAME


def summarise_solver_log(log_text: str) -> dict:
    """Extract the last iteration's numbers from the solver's own log.

    The estimator prints one ``Current residual`` and one ``Parameter update``
    line per iteration, plus a conditioning warning.  When the fit diverges
    these are the only record of how far it got, so they are carried into the
    sidecar: the last update is what blew up, and the condition numbers are what
    explain why.

    Parameters
    ----------
    log_text : str
        The contents of the fit's ``estimation_log.log``.

    Returns
    -------
    dict
        ``n_iterations``, ``last_residual``, ``last_parameter_update`` and
        ``condition_numbers``.  A value the log does not carry is ``None`` (or
        an empty list), so an unreadable log yields an empty summary rather than
        an error.
    """
    residuals = [float(value) for value in _RESIDUAL_PATTERN.findall(log_text)]
    updates = [
        [float(value) for value in _NUMBER_PATTERN.findall(match)]
        for match in _UPDATE_PATTERN.findall(log_text)
    ]
    conditions = [float(value) for value in _CONDITION_PATTERN.findall(log_text)]

    return {
        "n_iterations": len(residuals),
        "last_residual": residuals[-1] if residuals else None,
        "last_parameter_update": updates[-1] if updates else None,
        "condition_numbers": conditions,
    }


def is_divergence(error: BaseException, log_text: str = "") -> bool:
    """Return whether *error* is a runaway fit rather than a bug.

    The estimator raises the same ``RuntimeError`` for a diverged fit as for a
    broken observation model, so the exception alone cannot decide.  A diverged
    fit is recognised by what the solver printed before it failed: the
    propagator reports a non-finite state, or reports that it terminated early.
    Neither can happen before the parameters have moved, so a failure that
    prints neither is a genuine error and must not be recorded as a divergence.

    Parameters
    ----------
    error : BaseException
        The exception the estimator raised.
    log_text : str, optional
        The solver's log, captured up to the failure.

    Returns
    -------
    bool
        ``True`` when the log carries one of :data:`DIVERGENCE_MARKERS`.
    """
    haystack = f"{error}\n{log_text}"
    return any(marker in haystack for marker in DIVERGENCE_MARKERS)


def write_divergence_report(
    directory: str | Path,
    error: BaseException,
    log_text: str = "",
) -> Path:
    """Write the sidecar that records a diverged fit.

    Parameters
    ----------
    directory : str | Path
        The fit's Hydra run directory.  Created if it does not exist.
    error : BaseException
        The exception the estimator raised.  Its type, message and traceback are
        recorded, so a genuine bug is still visible in the sidecar rather than
        being silently reported as a divergence.
    log_text : str, optional
        The solver's log, summarised by :func:`summarise_solver_log`.

    Returns
    -------
    Path
        The path the sidecar was written to.
    """
    path = divergence_report_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "converged": False,
        "reason": "diverged",
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "exception": {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            ),
        },
        "solver_log": summarise_solver_log(log_text),
    }
    path.write_text(json.dumps(report, indent=2) + "\n")
    return path


def read_divergence_report(directory: str | Path) -> dict | None:
    """Return the divergence verdict for the fit run in *directory*.

    Parameters
    ----------
    directory : str | Path
        The fit's Hydra run directory.

    Returns
    -------
    dict | None
        The sidecar's contents, or ``None`` when the fit produced an artifact.
        An unreadable sidecar is reported as a divergence with no detail, which
        is the conservative reading: a fit whose verdict cannot be read is not
        treated as a success.
    """
    path = divergence_report_path(directory)
    if not path.is_file():
        return None

    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        logger.warning(
            "Unreadable divergence report at %s (%s); treating the fit as diverged.",
            path,
            error,
        )
        return {"converged": False, "reason": "unreadable divergence report"}
