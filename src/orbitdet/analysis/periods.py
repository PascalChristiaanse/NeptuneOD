"""Physically motivated periods the residual diagnostics test against.

The sine scan asks how much amplitude sits at a *named* period, and the
periodogram draws the same periods as guides.  Which periods are worth naming
depends on the body: an albedo marking repeats at the body's rotation period,
and that differs by more than an order of magnitude between Triton (5.877 d) and
Nereid (0.483 d).  Testing Triton's rotation on Nereid's residuals would ask a
question no physical effect could answer.

The Gaia periods are the same for every body, because they are properties of the
*observer* rather than of the target: the satellite's spin sets the scanning-law
cadence, and its precession modulates the scan angle over a season.  The synodic
month and the year are the beat and the seasonal cycle that any unmodelled
solar, thermal or parallax effect would repeat at.

This module is deliberately free of plotting and table imports.  The figures and
the table both read it, and the table layer must not import the plotting layer,
so the list lives here rather than in either of them.
"""

from __future__ import annotations

__all__ = [
    "GAIA_SPIN_PERIOD_DAYS",
    "GAIA_PRECESSION_PERIOD_DAYS",
    "SYNODIC_MONTH_DAYS",
    "ANNUAL_PERIOD_DAYS",
    "ROTATION_PERIOD_DAYS",
    "rotation_period_days",
    "named_periods",
]

#: Gaia's spin period (days): one full rotation of the satellite, which sets the
#: cadence of the scanning law and so the period of any attitude artefact.
GAIA_SPIN_PERIOD_DAYS = 6.0 / 24.0

#: Gaia's precession period (days): the slow cone the spin axis traces, which
#: modulates the scan angle over a season.
GAIA_PRECESSION_PERIOD_DAYS = 63.0

#: The synodic month (days), the beat between the Sun's and the Moon's motion.
SYNODIC_MONTH_DAYS = 29.53

#: The annual period (days), which any unmodelled solar or thermal effect and any
#: parallax error would repeat at.
ANNUAL_PERIOD_DAYS = 365.25

#: Rotation periods (days) of the bodies the diagnostics are run for, the period
#: an albedo marking on the surface would repeat at.
#:
#: Triton and Proteus are in synchronous rotation, so their period is the
#: prime-meridian rate in ``pck00010.tpc``: ``360 / BODY80x_PM``.  Triton's is
#: quoted as the round 5.877 d the literature uses; Proteus's is the kernel value
#: (320.7654228 deg/day, so 1.1223 d).
#:
#: Nereid is *not* in synchronous rotation and ``pck00010.tpc`` carries no prime
#: meridian for it.  The value here is the commonly quoted ~11.6 h, which is
#: poorly determined: a rotation period that uncertain is a weak prior, so a
#: significant amplitude at it is a hint rather than a measurement.
#:
#: Only the bodies Gaia actually resolves are listed.  Galatea and Larissa are
#: absent because Gaia has no astrometry of them: the DR4 entries carrying those
#: names are the main-belt asteroids 74 Galatea and 1162 Larissa, not the moons.
ROTATION_PERIOD_DAYS: dict[str, float] = {
    "Triton": 5.877,
    "Nereid": 0.483,
    "Proteus": 1.1223,
}


def rotation_period_days(target_name: str | None) -> float | None:
    """Return the rotation period of *target_name*, or ``None`` when unknown.

    Parameters
    ----------
    target_name : str, optional
        The observed body's name, as the standard frame records it.

    Returns
    -------
    float | None
        The rotation period in days, or ``None`` for a body this module does not
        know.  A caller that gets ``None`` should drop the rotation entry rather
        than guess a period.
    """
    if target_name is None:
        return None
    return ROTATION_PERIOD_DAYS.get(str(target_name).strip())


def named_periods(target_name: str | None = None) -> tuple[tuple[str, float], ...]:
    """Return the named periods to test, with the effect each would indicate.

    The rotation entry is the target's own, so the same diagnostic asks a
    physically meaningful question of every body.  It is omitted when the body's
    rotation period is unknown, because a wrong period is worse than no period.

    Parameters
    ----------
    target_name : str, optional
        The observed body's name.  ``None`` yields the observer-only periods.

    Returns
    -------
    tuple[tuple[str, float], ...]
        ``(label, period in days)`` pairs, in the order the figures draw them.
    """
    periods: list[tuple[str, float]] = []
    rotation = rotation_period_days(target_name)
    if rotation is not None:
        periods.append((f"{target_name} rotation", rotation))
    periods.extend(
        (
            ("Gaia spin", GAIA_SPIN_PERIOD_DAYS),
            ("Synodic month", SYNODIC_MONTH_DAYS),
            ("Gaia precession", GAIA_PRECESSION_PERIOD_DAYS),
            ("Annual", ANNUAL_PERIOD_DAYS),
        )
    )
    return tuple(periods)
