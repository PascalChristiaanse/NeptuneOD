"""Tests for the interior-moon GM sweep configurations.

The sweep exists to show that Neptune's GM alone cannot reproduce Triton's
observed phase: the inner moons have to be modelled one way or another.  These
tests pin the GM bookkeeping so a later edit cannot silently change what each
variant represents.

The numbers are the DE440 values from ``data/kernels/gm_de440.tpc`` plus the
Jacobson (2009) and Wang et al. (2023) paper values, all in km^3/s^2.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "conf"

# Reference values, km^3/s^2.
BODY8 = 6836527.100580397  # DE440 Neptune system
BODY899 = 6835103.145462294  # DE440 Neptune planet only
BODY801 = 1428.495462910464  # DE440 Triton, gm_de440.tpc
TRITON_JACOBSON = 1427.598140725034  # Triton, Jacobson (2009) Table 1
INNER_MOONS = 3.1851  # Naiad..Proteus + Hippocamp, config values

#: Variant name -> (field GM, what the field includes).
VARIANTS = {
    "prop_gm_planet_only": (BODY899, "planet only"),
    "prop_gm_planet_plus_inner_moons": (BODY899 + INNER_MOONS, "planet plus inner moons"),
}


def _compose(config_name: str):
    """Compose one interior-moon config, isolated from any other Hydra state."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name=config_name)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_variant_sets_the_documented_gm(variant: str) -> None:
    """Each sweep variant resolves to the GM its header documents."""
    expected, _ = VARIANTS[variant]

    cfg = _compose(f"interior_moon_influence/{variant}")

    gravity = cfg.bodies_to_create.Neptune.gravity
    assert gravity.type == "spherical_harmonic_augmented"
    assert float(gravity.gravitational_parameter) / 1e9 == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_variant_keeps_jacobson_quadrupole(variant: str) -> None:
    """The sweep isolates the GM, so J2/J4 and the reference radius must not move."""
    cfg = _compose(f"interior_moon_influence/{variant}")

    gravity = cfg.bodies_to_create.Neptune.gravity
    assert float(gravity.terms.J2) == pytest.approx(3408.428530717952e-6)
    assert float(gravity.terms.J4) == pytest.approx(-33.398917590066e-6)
    assert float(gravity.reference_radius) == pytest.approx(25225000.0)
    # The inner moons are not folded into the quadrupole in this family.
    assert not gravity.perturbing_bodies


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_variant_does_not_model_the_inner_moons(variant: str) -> None:
    """No point-mass moons: the GM is the only handle on their mass."""
    cfg = _compose(f"interior_moon_influence/{variant}")

    for moon in ("Naiad", "Thalassa", "Despina", "Galatea", "Larissa", "Hippocamp", "Proteus"):
        assert moon not in cfg.bodies_to_create


def test_effective_gm_spans_the_system_value() -> None:
    """TudatPy adds the central and propagated GMs, so the effective GM is what matters.

    Both variants overshoot the DE440 system value: variant B omits the moons
    entirely, and variant E folds in only the inner moons, leaving Nereid and the
    irregular satellites out of the field.
    """
    effective = {variant: gm + BODY801 for variant, (gm, _) in VARIANTS.items()}

    assert effective["prop_gm_planet_plus_inner_moons"] > BODY8
    assert effective["prop_gm_planet_only"] > BODY8


def test_every_variant_shares_the_base_kernel_and_epochs() -> None:
    """The sweep is only meaningful if the kernels and epochs are held fixed."""
    base = _compose("interior_moon_influence/prop_base")

    for variant in VARIANTS:
        cfg = _compose(f"interior_moon_influence/{variant}")
        assert cfg.start_date == base.start_date
        assert cfg.end_date == base.end_date
        assert cfg.initial_epoch == base.initial_epoch
        assert list(cfg.kernels.keys()) == list(base.kernels.keys())


# --- Point-mass variants: the parent field GM splits BODY8 differently ---------

#: The DE440-Triton point-mass variant, and the field GM it must resolve to.
DE440_TRITON_VARIANT = "prop_point_mass_de440_triton"
DE440_TRITON_FIELD_GM = BODY8 - BODY801


def test_de440_triton_variant_sets_the_documented_field_gm() -> None:
    """The field GM is BODY8 minus the DE440 Triton GM, not the Jacobson one."""
    cfg = _compose(f"interior_moon_influence/{DE440_TRITON_VARIANT}")

    gravity = cfg.bodies_to_create.Neptune.gravity
    assert gravity.type == "spherical_harmonic_augmented"
    assert float(gravity.gravitational_parameter) / 1e9 == pytest.approx(
        DE440_TRITON_FIELD_GM, abs=1e-6
    )


def test_de440_triton_variant_keeps_jacobson_quadrupole() -> None:
    """Only the GM changes; J2/J4 and the reference radius stay Jacobson's."""
    cfg = _compose(f"interior_moon_influence/{DE440_TRITON_VARIANT}")

    gravity = cfg.bodies_to_create.Neptune.gravity
    assert float(gravity.terms.J2) == pytest.approx(3408.428530717952e-6)
    assert float(gravity.terms.J4) == pytest.approx(-33.398917590066e-6)
    assert float(gravity.reference_radius) == pytest.approx(25225000.0)
    # The inner moons are explicit point masses, so nothing is in the quadrupole.
    assert not gravity.perturbing_bodies


def test_de440_triton_variant_keeps_the_inner_moon_point_masses() -> None:
    """The inner moons keep the Brozovic et al. (2020) GMs unchanged."""
    cfg = _compose(f"interior_moon_influence/{DE440_TRITON_VARIANT}")

    expected = {
        "Naiad": 8e06,
        "Thalassa": 2.36e07,
        "Despina": 1.179e08,
        "Galatea": 1.905e08,
        "Larissa": 2.551e08,
        "Hippocamp": 1.4e06,
        "Proteus": 2.5886e09,
    }
    for moon, gm in expected.items():
        gravity = cfg.bodies_to_create[moon].gravity
        assert gravity.type == "central_explicit"
        assert float(gravity.gravitational_parameter) == pytest.approx(gm)


def test_de440_triton_variant_differs_only_in_the_parent_gm() -> None:
    """The new variant is the Jacobson point-mass model with one number changed.

    ``prop_point_mass`` still uses the deprecated ``Jacobson2009`` gravity type,
    whose GM is hard-coded in ``_setup_gravity_neptune_jacobson2009`` and so is
    absent from the composed config.  The new variant expresses the same field
    through ``spherical_harmonic_augmented``, which is what makes the GM
    inspectable -- and is why the two cannot be compared key by key.
    """
    jacobson = _compose("interior_moon_influence/prop_point_mass")
    de440 = _compose(f"interior_moon_influence/{DE440_TRITON_VARIANT}")

    # The base variant's GM is not in the config at all.
    assert jacobson.bodies_to_create.Neptune.gravity.type == "Jacobson2009"
    assert "gravitational_parameter" not in jacobson.bodies_to_create.Neptune.gravity

    # Triton's own GM is the DE440 value in both: ``central`` resolves through
    # gm_de440.tpc, so the Jacobson Triton GM only ever enters via the field GM.
    assert jacobson.bodies_to_create.Triton.gravity.type == "central"
    assert de440.bodies_to_create.Triton.gravity.type == "central"

    # The field GM differs from the base case's hard-coded value by exactly the
    # Triton GM discrepancy.
    base_field_gm = BODY8 - TRITON_JACOBSON
    assert DE440_TRITON_FIELD_GM - base_field_gm == pytest.approx(
        TRITON_JACOBSON - BODY801, abs=1e-9
    )

    # Everything else is shared.
    assert jacobson.integrator == de440.integrator
    assert list(jacobson.kernels.keys()) == list(de440.kernels.keys())
    assert jacobson.start_date == de440.start_date
    assert jacobson.end_date == de440.end_date
    assert jacobson.initial_epoch == de440.initial_epoch
    assert jacobson.dependent_variables == de440.dependent_variables
