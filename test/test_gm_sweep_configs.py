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
BODY801 = 1428.495463  # DE440 Triton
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
