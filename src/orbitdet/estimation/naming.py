"""Display names for the parameters of a saved estimation run.

An :class:`~tudatpy.estimation.estimation_analysis.EstimationOutput` stores the
parameter vector but not what its entries mean: the covariance, the parameter
history and the formal errors are all indexed by position, and the artifact
carries no identifiers.  A figure that labels them therefore has to recover the
parameter set some other way.

The fit's run directory holds the answer.  ``initialize`` writes the resolved
configuration to ``config.yaml`` beside the artifact, including the
``estimation.parameters_to_estimate`` block that selected the parameters, so the
set can be rebuilt exactly as the fit built it.  :func:`fit_parameter_layout`
does that, and :func:`parameter_name_overrides` turns the resulting block layout
into display names.

Only the *additional* parameters are named here.  The initial state is left to
the plotter, because its labels depend on the frame the figure draws in (RSW for
the covariance plots, Cartesian for the heatmaps).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from tudatpy.astro.time_representation import iso_string_to_epoch_time_object

from orbitdet.estimation.estimators import (
    ParameterBlock,
    get_estimatable_parameters,
    get_parameter_block_layout,
)

logger = logging.getLogger(__name__)

#: Display name of every scalar in each additional parameter block, in
#: parameter-vector order.  The names follow the LaTeX convention the table and
#: figure configs already use (see ``conf/parameter_sweeps/table_sweep_comparison.yaml``).
#:
#: The list length must match the block size TudatPy builds for the key; a
#: mismatch is a stale entry here rather than a property of the fit, so
#: :func:`parameter_name_overrides` raises instead of mislabelling the figure.
PARAMETER_DISPLAY_NAMES: dict[str, tuple[str, ...]] = {
    "neptune_GM": ("$GM_{\\mathrm{N}}$",),
    "triton_GM": ("$GM_{\\mathrm{T}}$",),
    "neptune_j2": ("$J_{2}$",),
    "neptune_j4": ("$J_{4}$",),
    "neptune_j2_j4": ("$J_{2}$", "$J_{4}$"),
    "iau_rotation_model_pole": ("$\\alpha_0$", "$\\delta_0$"),
    "iau_rotation_model_pole_rate": ("$\\dot{\\alpha}_0$", "$\\dot{\\delta}_0$"),
    "iau_rotation_model_pole_librations_order1": ("$\\alpha_1$", "$\\delta_1$"),
    "iau_rotation_model_pole_librations_order2": (
        "$\\alpha_1$",
        "$\\delta_1$",
        "$\\alpha_2$",
        "$\\delta_2$",
    ),
    "neptune_inverse_tidal_quality_factor": ("$1/Q_{\\mathrm{N}}$",),
    "neptune_tidal_time_lag": ("$\\tau_{\\mathrm{N}}$",),
}


@dataclass(frozen=True)
class _FitEpochs:
    """The three epochs the simulation builders read, taken from a fit config.

    A saved fit config carries the arc as ISO strings, so the builders cannot be
    handed the runtime context of the plotting process: that one describes the
    figure's own run, not the fit's.
    """

    start_epoch: object
    end_epoch: object
    initial_epoch: object


def _fit_epochs(cfg: DictConfig) -> _FitEpochs:
    """Read the fit's arc from its saved configuration."""
    return _FitEpochs(
        start_epoch=iso_string_to_epoch_time_object(cfg.start_date),
        end_epoch=iso_string_to_epoch_time_object(cfg.end_date),
        initial_epoch=iso_string_to_epoch_time_object(cfg.initial_epoch),
    )


def load_fit_config(fit_dir: str | Path) -> DictConfig | None:
    """Load the resolved configuration a fit saved beside its artifacts.

    Parameters
    ----------
    fit_dir : str or Path
        The fit's run directory, i.e. the directory holding
        ``estimation_output.tudat``.

    Returns
    -------
    DictConfig or None
        The saved configuration, or ``None`` when the directory holds none (a
        fit from before the config was saved, or a diverged fit).
    """
    path = Path(fit_dir) / "config.yaml"
    if not path.is_file():
        logger.warning(
            "No saved config at %s, so the parameter names cannot be derived from the fit.",
            path,
        )
        return None
    return OmegaConf.load(path)


def fit_parameter_layout(fit_dir: str | Path) -> list[ParameterBlock] | None:
    """Rebuild the parameter set a saved fit estimated and describe its layout.

    The parameter set is rebuilt from the fit's own ``config.yaml`` rather than
    from the figure's config, because only the fit's config records which
    parameters that fit actually estimated.  SPICE kernels must already be
    furnished.

    Parameters
    ----------
    fit_dir : str or Path
        The fit's run directory.

    Returns
    -------
    list[ParameterBlock] or None
        One block per estimated parameter, in parameter-vector order, or
        ``None`` when the fit saved no configuration.
    """
    cfg = load_fit_config(fit_dir)
    if cfg is None:
        return None

    # Imported here rather than at module level: the simulation builders pull in
    # the data layer, which nothing else in orbitdet.estimation needs.
    from orbitdet.simulation import (
        get_dynamical_model,
        get_environment,
        get_integrator_settings,
        get_propagator_settings,
    )

    ctx = _fit_epochs(cfg)
    bodies = get_environment(cfg, ctx)
    accelerations = get_dynamical_model(cfg, ctx, bodies)
    integrator = get_integrator_settings(cfg, ctx)
    propagator = get_propagator_settings(
        cfg, ctx, accelerations, integrator, dependent_variables_to_save=[]
    )
    parameter_set = get_estimatable_parameters(cfg, ctx, propagator, bodies)
    return get_parameter_block_layout(cfg, parameter_set)


def parameter_name_overrides(layout: list[ParameterBlock]) -> dict[int, str]:
    """Map parameter-vector index to display name for every non-state block.

    The initial-state block is skipped: its labels depend on the frame the
    figure draws in, so the plotter keeps supplying them from its own defaults.

    Parameters
    ----------
    layout : list[ParameterBlock]
        The block layout of the estimated parameter set, as returned by
        :func:`fit_parameter_layout` or
        :func:`~orbitdet.estimation.estimators.get_parameter_block_layout`.

    Returns
    -------
    dict[int, str]
        Display name per parameter index, covering only the additional
        parameters.  A block with no entry in :data:`PARAMETER_DISPLAY_NAMES` is
        left out, so the plotter falls back to ``p<i>`` for it.

    Raises
    ------
    ValueError
        If a block's size disagrees with the number of display names configured
        for its key.
    """
    overrides: dict[int, str] = {}
    for block in layout:
        if block.key == "initial_state":
            continue
        names = PARAMETER_DISPLAY_NAMES.get(block.key)
        if names is None:
            logger.warning(
                "No display name configured for parameter '%s'; its %d entries stay labelled p<i>.",
                block.key,
                block.size,
            )
            continue
        if len(names) != block.size:
            raise ValueError(
                f"Parameter '{block.key}' has {block.size} entries but "
                f"{len(names)} display names are configured. Update "
                "orbitdet.estimation.naming.PARAMETER_DISPLAY_NAMES."
            )
        for offset, name in enumerate(names):
            overrides[block.start + offset] = name
    return overrides


__all__ = [
    "PARAMETER_DISPLAY_NAMES",
    "fit_parameter_layout",
    "load_fit_config",
    "parameter_name_overrides",
]
