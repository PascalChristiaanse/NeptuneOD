"""Tests that a config's kernel set covers every body its dynamics creates.

A dynamics config can create bodies whose ephemerides are resolved from SPICE
(``direct_spice`` / ``interpolated_spice``).  If the composed kernel set has no
SPK coverage for one of them, the environment still builds -- the body exists,
its settings are valid -- and the failure only surfaces when the ephemeris is
first evaluated, deep inside the propagation.

That failure mode is not a clean SPICE error.  The final-ephemeris fit crashed
with a SIGSEGV inside
``SingleArcCombinedStateTransitionAndSensitivityMatrixInterface``: the
unresolvable ephemeris corrupted the variational-equation state, leaving the
state-transition-matrix interpolator with a bad vtable pointer.  The crash
point was several layers away from the cause, and the only clue was a core dump.

The regression this guards is concrete: commit ``20657ca`` switched the final fit
to ``point_masses_de440_voyager_gaia``, which creates the seven inner moons as
explicit point masses, but left the kernel set at ``nep097_gaia``, whose
``nep097.bsp`` carries Neptune and Triton only.

These tests compose the configs and interrogate the kernel pool directly.  They
need the kernels on disk; ``KernelManager`` downloads any that are missing, so a
cold checkout needs network access once.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import spiceypy as spice
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from orbitdet.data import KernelManager

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "conf"

#: Ephemeris types that resolve through the SPICE kernel pool.  The others
#: (``tabulated_from_gaia``, ``tabulated_from_ancillary_file``) build their own
#: state history from a dataset and need no SPK coverage.
SPICE_EPHEMERIS_TYPES = {"direct_spice", "interpolated_spice"}

#: The seven inner moons the point-mass dynamics creates, in NAIF order.
INNER_MOONS = ["Naiad", "Thalassa", "Despina", "Galatea", "Larissa", "Hippocamp", "Proteus"]


def _compose(config_name: str):
    """Compose one config, isolated from any other Hydra state."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name=config_name)


def _spice_bodies(cfg) -> dict[str, str]:
    """Return ``body -> SPICE name`` for every body with a SPICE ephemeris."""
    bodies = {}
    for body, settings in cfg.bodies_to_create.items():
        ephemeris = settings.get("ephemeris")
        if ephemeris is None or ephemeris.get("type") not in SPICE_EPHEMERIS_TYPES:
            continue
        # ``use_body_name`` lets a body be a renamed twin of a SPICE body, e.g.
        # "Triton Spice" resolving to Triton.
        bodies[body] = str(ephemeris.get("use_body_name", body))
    return bodies


def _furnish(cfg) -> None:
    """Furnish the config's kernels into the process-wide SPICE pool."""
    spice.kclear()
    manager = KernelManager(cfg)
    manager.download_all_kernels()
    manager.furnish()


@pytest.fixture(scope="module")
def estimation_cfg():
    """The final-ephemeris estimation config, the one that regressed."""
    return _compose("final_ephemeris/estimation_final")


def test_estimation_config_creates_the_inner_moons(estimation_cfg) -> None:
    """The point-mass dynamics is what makes the kernel coverage necessary.

    If this ever stops holding, the coverage test below would pass vacuously and
    the guard would be worthless.
    """
    for moon in INNER_MOONS:
        assert moon in estimation_cfg.bodies_to_create, (
            f"{moon} is not created by the estimation dynamics; the kernel-coverage "
            "test no longer guards the regression it was written for."
        )


def test_estimation_kernel_set_covers_every_spice_body(estimation_cfg) -> None:
    """Every SPICE-resolved body must be evaluable at both ends of the arc.

    The arc endpoints are the strictest test: an SPK that covers the fit window
    but not its full extent would still fail here, which is what the fit needs.
    """
    _furnish(estimation_cfg)

    start = spice.str2et(str(estimation_cfg.start_date))
    end = spice.str2et(str(estimation_cfg.end_date))

    failures = []
    for body, spice_name in _spice_bodies(estimation_cfg).items():
        try:
            code = spice.bodn2c(spice_name)
        except Exception:
            # ``bodn2c`` raises ``NotFoundError`` for a name the kernel pool does
            # not map, which is what a missing ``neptune_satellites.tf`` looks
            # like for Hippocamp.
            failures.append(f"{body} ({spice_name}): no NAIF code in the kernel pool")
            continue
        for epoch, label in ((start, "start"), (end, "end")):
            try:
                spice.spkezr(str(code), epoch, "J2000", "NONE", "0")
            except spice.utils.exceptions.SpiceSPKINSUFFDATA:
                failures.append(f"{body} ({spice_name}): no SPK coverage at the arc {label}")

    assert not failures, (
        "The kernel set does not cover every body the dynamics creates.  This is "
        "the condition that crashed the final-ephemeris fit with a SIGSEGV:\n  "
        + "\n  ".join(failures)
    )


def test_estimation_kernel_set_keeps_nep097_triton(estimation_cfg) -> None:
    """The reference ephemeris must stay NEP097.

    The chapter's figures are documented as "the fitted trajectory minus NEP097",
    and the post-fit residual titles say "with respect to NEP097".  The inner
    moons are only available in NEP098, which also carries its own Triton; the
    kernel set therefore loads the NEP098 parts first and ``nep097.bsp`` last, so
    SPICE resolves Triton from NEP097.  A pure ``nep098`` set would move the
    reference by up to 420 km over the fitted arc and silently change the subject
    of every one of those figures.
    """
    _furnish(estimation_cfg)
    mixed = spice.spkezr("801", spice.str2et("1989-08-25T00:00:00"), "J2000", "NONE", "899")[0]

    # Reference: NEP097 alone.
    spice.kclear()
    for kernel in ("naif0012.tls", "pck00010.tpc", "gm_de440.tpc", "de440.bsp", "nep097.bsp"):
        spice.furnsh(str(REPO_ROOT / "data" / "kernels" / kernel))
    reference = spice.spkezr("801", spice.str2et("1989-08-25T00:00:00"), "J2000", "NONE", "899")[0]

    for axis, (got, want) in enumerate(zip(mixed[:3], reference[:3])):
        assert got == pytest.approx(want, abs=1e-6), (
            f"Triton axis {axis} differs from NEP097 by {got - want:.6f} km; the "
            "kernel load order no longer lets nep097.bsp win for Triton."
        )


def test_estimation_kernel_set_loads_nep097_after_the_nep098_parts(estimation_cfg) -> None:
    """The load order is load-bearing, so pin it in the composed config.

    SPICE resolves a body from the last kernel loaded that covers it.  The
    coverage test above would still pass with the two generations swapped, but
    Triton would then come from NEP098 -- so the order needs its own assertion.
    """
    names = list(estimation_cfg.kernels.keys())

    nep098_parts = [name for name in names if name.startswith("nep098_part-")]
    assert nep098_parts, "the kernel set no longer loads the NEP098 parts"
    assert "nep097.bsp" in names, "the kernel set no longer loads nep097.bsp"

    last_nep098 = max(names.index(name) for name in nep098_parts)
    assert names.index("nep097.bsp") > last_nep098, (
        f"nep097.bsp must be loaded after the nep098 parts so it wins for Triton; got order {names}"
    )


def test_estimation_kernel_set_furnishes_the_gaia_frame(estimation_cfg) -> None:
    """The Gaia SPK and frame are what the Gaia observation model resolves against."""
    _furnish(estimation_cfg)

    assert "gaia_flp.bsp" in estimation_cfg.kernels
    assert "gaia_v01.tf" in estimation_cfg.kernels
    # ``namfrm`` returns 0 for a frame that is not in the kernel pool, so a
    # non-zero code is what proves the FK was furnished.
    assert spice.namfrm("GAIA_SPACECRAFT") != 0


# ----------------------------------------------------------------------
# The Nereid kernel set
# ----------------------------------------------------------------------
#
# Nereid is not in ``nep097.bsp`` at all, so the Nereid pre-fit stage needs a
# kernel that carries it.  ``nep105.bsp`` is the one that does so *without*
# replacing Triton, which is what these tests pin: the Nereid stage must be able
# to resolve Nereid, and adding it must not move the Triton reference the rest of
# the chapter is drawn against.


@pytest.fixture(scope="module")
def nereid_cfg():
    """The Nereid pre-fit residual config."""
    return _compose("prefit_residuals/calc_gaia_nereid")


def test_nereid_config_creates_nereid(nereid_cfg) -> None:
    """The stage is about Nereid, so the dynamics must create it.

    If this stops holding the coverage test below would pass vacuously.
    """
    assert "Nereid" in nereid_cfg.bodies_to_create
    assert nereid_cfg.bodies_to_create.Nereid.ephemeris.type == "direct_spice"


def test_nereid_kernel_set_covers_nereid(nereid_cfg) -> None:
    """Nereid must be evaluable at both ends of the arc.

    ``nep097.bsp`` carries Neptune and Triton only, so without ``nep105.bsp``
    this fails with ``SPICE(SPKINSUFFDATA)`` - the same class of failure the
    inner-moon regression produced, one layer further from the cause.
    """
    _furnish(nereid_cfg)

    start = spice.str2et(str(nereid_cfg.start_date))
    end = spice.str2et(str(nereid_cfg.end_date))

    for epoch, label in ((start, "start"), (end, "end")):
        try:
            spice.spkezr("NEREID", epoch, "J2000", "NONE", "0")
        except spice.utils.exceptions.SpiceSPKINSUFFDATA:
            pytest.fail(
                f"the Nereid kernel set has no SPK coverage for Nereid at the arc "
                f"{label} ({spice.et2utc(epoch, 'ISOC', 1)}); nep105.bsp is what "
                "supplies it."
            )


def test_nereid_kernel_set_keeps_nep097_triton(nereid_cfg) -> None:
    """Adding Nereid must not move the Triton reference.

    ``nep105.bsp`` also carries Neptune and the DE440 bodies, so it is loaded
    last and would win for anything it covers.  It carries no Triton, so Triton
    stays on NEP097 - but ``nep098_part-1.bsp`` is the other kernel that carries
    Nereid and it *does* replace Triton (by up to 473 m over the fitted arc).
    Swapping one for the other would silently change the subject of every Triton
    figure in the chapter, so the choice is pinned here.
    """
    _furnish(nereid_cfg)
    mixed = spice.spkezr("801", spice.str2et("1989-08-25T00:00:00"), "J2000", "NONE", "899")[0]

    # Reference: NEP097 alone.
    spice.kclear()
    for kernel in ("naif0012.tls", "pck00010.tpc", "gm_de440.tpc", "de440.bsp", "nep097.bsp"):
        spice.furnsh(str(REPO_ROOT / "data" / "kernels" / kernel))
    reference = spice.spkezr("801", spice.str2et("1989-08-25T00:00:00"), "J2000", "NONE", "899")[0]

    for axis, (got, want) in enumerate(zip(mixed[:3], reference[:3])):
        assert got == pytest.approx(want, abs=1e-6), (
            f"Triton axis {axis} differs from NEP097 by {got - want:.6f} km; the "
            "Nereid kernel set no longer lets nep097.bsp win for Triton."
        )


def test_nereid_kernel_set_loads_nep105_last(nereid_cfg) -> None:
    """The load order is load-bearing, so pin it in the composed config.

    SPICE resolves a body from the last kernel loaded that covers it.  The
    coverage test above would still pass with ``nep105.bsp`` loaded before
    ``nep097.bsp``, but Neptune would then come from NEP105 - which happens to
    agree, but only by coincidence that should not be relied on silently.
    """
    names = list(nereid_cfg.kernels.keys())

    assert "nep105.bsp" in names, "the Nereid kernel set no longer loads nep105.bsp"
    assert "nep097.bsp" in names, "the Nereid kernel set no longer loads nep097.bsp"
    assert names.index("nep105.bsp") > names.index("nep097.bsp"), (
        "nep105.bsp must be loaded after nep097.bsp so it adds Nereid without "
        f"overriding anything NEP097 already resolves; got order {names}"
    )


def test_nereid_kernel_set_does_not_use_nep098(nereid_cfg) -> None:
    """``nep098_part-1.bsp`` carries Nereid but replaces Triton, so it is excluded.

    This is the specific trap the kernel set's header documents.  A future edit
    that "simplifies" the set by reaching for the NEP098 part would pass the
    Nereid coverage test and quietly move Triton by 473 m.
    """
    names = list(nereid_cfg.kernels.keys())

    assert not [name for name in names if name.startswith("nep098_part-")], (
        "the Nereid kernel set loads a nep098 part; those replace Triton and would "
        f"move the chapter's reference ephemeris.  Got {names}"
    )


# ----------------------------------------------------------------------
# The Proteus kernel set
# ----------------------------------------------------------------------
#
# Proteus is not in ``nep097.bsp`` either, and unlike Nereid it is not in
# ``nep105.bsp``: it lives only in ``nep098_part-3.bsp``.  That part also carries
# its own Triton and Neptune, so the set loads it first and ``nep097.bsp`` last -
# the same order ``nep097_gaia_inner_moons`` uses.  These tests pin both halves:
# Proteus must resolve, and Triton and Neptune must stay on NEP097.


@pytest.fixture(scope="module")
def proteus_cfg():
    """The Proteus pre-fit residual config."""
    return _compose("prefit_residuals/calc_gaia_proteus")


def test_proteus_config_creates_proteus(proteus_cfg) -> None:
    """The stage is about Proteus, so the dynamics must create it.

    If this stops holding the coverage test below would pass vacuously.
    """
    assert "Proteus" in proteus_cfg.bodies_to_create
    assert proteus_cfg.bodies_to_create.Proteus.ephemeris.type == "direct_spice"


def test_proteus_kernel_set_covers_proteus(proteus_cfg) -> None:
    """Proteus must be evaluable at both ends of the arc.

    ``nep097.bsp`` carries Neptune and Triton only, so without the NEP098 part
    this fails with ``SPICE(SPKINSUFFDATA)``.
    """
    _furnish(proteus_cfg)

    start = spice.str2et(str(proteus_cfg.start_date))
    end = spice.str2et(str(proteus_cfg.end_date))

    for epoch, label in ((start, "start"), (end, "end")):
        try:
            spice.spkezr("PROTEUS", epoch, "J2000", "NONE", "0")
        except spice.utils.exceptions.SpiceSPKINSUFFDATA:
            pytest.fail(
                f"the Proteus kernel set has no SPK coverage for Proteus at the arc "
                f"{label} ({spice.et2utc(epoch, 'ISOC', 1)}); nep098_part-3.bsp is "
                "what supplies it."
            )


def test_proteus_kernel_set_keeps_nep097_triton(proteus_cfg) -> None:
    """Adding Proteus must not move the Triton reference.

    ``nep098_part-3.bsp`` carries its own Triton, so it is loaded first and
    ``nep097.bsp`` last.  Swapping the order would move Triton by up to 420 km
    over the fitted arc and silently change the subject of every Triton figure in
    the chapter.
    """
    _furnish(proteus_cfg)
    mixed = spice.spkezr("801", spice.str2et("1989-08-25T00:00:00"), "J2000", "NONE", "899")[0]

    # Reference: NEP097 alone.
    spice.kclear()
    for kernel in ("naif0012.tls", "pck00010.tpc", "gm_de440.tpc", "de440.bsp", "nep097.bsp"):
        spice.furnsh(str(REPO_ROOT / "data" / "kernels" / kernel))
    reference = spice.spkezr("801", spice.str2et("1989-08-25T00:00:00"), "J2000", "NONE", "899")[0]

    for axis, (got, want) in enumerate(zip(mixed[:3], reference[:3])):
        assert got == pytest.approx(want, abs=1e-6), (
            f"Triton axis {axis} differs from NEP097 by {got - want:.6f} km; the "
            "Proteus kernel set no longer lets nep097.bsp win for Triton."
        )


def test_proteus_kernel_set_keeps_nep097_neptune(proteus_cfg) -> None:
    """Neptune is the origin every residual is expressed against.

    NEP098's Neptune differs from NEP097's by 180 km at 2014 and 336 km at 2026,
    so a set that let the NEP098 part win for Neptune would move the origin of
    every residual in the chapter.  ``nep097.bsp`` loaded last is what prevents
    that, and this pins it.
    """
    _furnish(proteus_cfg)
    mixed = spice.spkezr("899", spice.str2et("2026-01-01T00:00:00"), "J2000", "NONE", "0")[0]

    spice.kclear()
    for kernel in ("naif0012.tls", "pck00010.tpc", "gm_de440.tpc", "de440.bsp", "nep097.bsp"):
        spice.furnsh(str(REPO_ROOT / "data" / "kernels" / kernel))
    reference = spice.spkezr("899", spice.str2et("2026-01-01T00:00:00"), "J2000", "NONE", "0")[0]

    for axis, (got, want) in enumerate(zip(mixed[:3], reference[:3])):
        assert got == pytest.approx(want, abs=1e-6), (
            f"Neptune axis {axis} differs from NEP097 by {got - want:.6f} km; the "
            "Proteus kernel set no longer lets nep097.bsp win for Neptune."
        )


def test_proteus_kernel_set_loads_nep097_after_the_nep098_parts(proteus_cfg) -> None:
    """The load order is load-bearing, so pin it in the composed config."""
    names = list(proteus_cfg.kernels.keys())

    nep098_parts = [name for name in names if name.startswith("nep098_part-")]
    assert nep098_parts, "the kernel set no longer loads a NEP098 part"
    assert "nep097.bsp" in names, "the kernel set no longer loads nep097.bsp"

    last_nep098 = max(names.index(name) for name in nep098_parts)
    assert names.index("nep097.bsp") > last_nep098, (
        "nep097.bsp must be loaded after the nep098 parts so it wins for Triton "
        f"and Neptune; got order {names}"
    )


# ----------------------------------------------------------------------
# The pole-comparison propagation
# ----------------------------------------------------------------------
#
# The pole comparison propagates Triton with the inner moons as explicit point
# masses, so it needs the same NEP098 coverage the final-ephemeris fit does.  It
# is a separate config, so it needs its own guard: switching the dynamics without
# switching the kernel set would leave the moons unresolvable and crash the
# propagation the same way ``20657ca`` crashed the fit.


@pytest.fixture(scope="module")
def pole_comparison_cfg():
    """The pole-comparison propagation config."""
    return _compose("pole_comparison/prefit_propagation")


def test_pole_comparison_config_creates_the_inner_moons(pole_comparison_cfg) -> None:
    """The point-mass dynamics is what makes the kernel coverage necessary."""
    for moon in INNER_MOONS:
        assert moon in pole_comparison_cfg.bodies_to_create, (
            f"{moon} is not created by the pole-comparison dynamics; the "
            "kernel-coverage test no longer guards the regression it was written for."
        )


def test_pole_comparison_kernel_set_covers_every_spice_body(pole_comparison_cfg) -> None:
    """Every SPICE-resolved body must be evaluable at both ends of the arc."""
    _furnish(pole_comparison_cfg)

    start = spice.str2et(str(pole_comparison_cfg.start_date))
    end = spice.str2et(str(pole_comparison_cfg.end_date))

    failures = []
    for body, spice_name in _spice_bodies(pole_comparison_cfg).items():
        try:
            code = spice.bodn2c(spice_name)
        except Exception:
            failures.append(f"{body} ({spice_name}): no NAIF code in the kernel pool")
            continue
        for epoch, label in ((start, "start"), (end, "end")):
            try:
                spice.spkezr(str(code), epoch, "J2000", "NONE", "0")
            except spice.utils.exceptions.SpiceSPKINSUFFDATA:
                failures.append(f"{body} ({spice_name}): no SPK coverage at the arc {label}")

    assert not failures, (
        "The pole-comparison kernel set does not cover every body its dynamics "
        "creates:\n  " + "\n  ".join(failures)
    )


def test_pole_comparison_kernel_set_keeps_nep097_triton(pole_comparison_cfg) -> None:
    """The figures difference the propagated trajectory against NEP097 Triton.

    ``relative_position(Triton Spice, Triton)`` is documented as the propagated
    trajectory minus NEP097, so the reference must not move to NEP098.
    """
    _furnish(pole_comparison_cfg)
    mixed = spice.spkezr("801", spice.str2et("1989-08-25T00:00:00"), "J2000", "NONE", "899")[0]

    spice.kclear()
    for kernel in ("naif0012.tls", "pck00010.tpc", "gm_de440.tpc", "de440.bsp", "nep097.bsp"):
        spice.furnsh(str(REPO_ROOT / "data" / "kernels" / kernel))
    reference = spice.spkezr("801", spice.str2et("1989-08-25T00:00:00"), "J2000", "NONE", "899")[0]

    for axis, (got, want) in enumerate(zip(mixed[:3], reference[:3])):
        assert got == pytest.approx(want, abs=1e-6), (
            f"Triton axis {axis} differs from NEP097 by {got - want:.6f} km; the "
            "pole-comparison kernel set no longer lets nep097.bsp win for Triton."
        )


def test_pole_comparison_kernel_set_loads_nep097_after_the_nep098_parts(
    pole_comparison_cfg,
) -> None:
    """The load order is load-bearing, so pin it in the composed config."""
    names = list(pole_comparison_cfg.kernels.keys())

    nep098_parts = [name for name in names if name.startswith("nep098_part-")]
    assert nep098_parts, "the kernel set no longer loads the NEP098 parts"
    assert "nep097.bsp" in names, "the kernel set no longer loads nep097.bsp"

    last_nep098 = max(names.index(name) for name in nep098_parts)
    assert names.index("nep097.bsp") > last_nep098, (
        "nep097.bsp must be loaded after the nep098 parts so it wins for Triton "
        f"and Neptune; got order {names}"
    )
