"""Pipeline stage: draw one estimation figure from a saved estimation output.

Loads a serialized :class:`~tudatpy.estimation.estimation_analysis.EstimationOutput`
and draws exactly one figure from it.  No estimation is re-run; the covariance,
parameter history and residual history are read straight off the artifact.

Runnable standalone::

    python scripts/plot_estimation_figure.py \\
        --config-name figures/parameter_correlation_heatmap \\
        estimation_output=results/initial_state_estimation/IAU2015/jacobson2009/estimation_output.tudat

Each figure config under ``conf/figures/`` is a Hydra root config, so selecting
it with ``--config-name`` is all a rule has to do.

The figure is written to ``<hydra.run.dir>/<figure name>.pdf`` plus a ``.fig``
pickle for interactive inspection.

Figures that need the system of bodies (``covariance_ellipses`` rotates the
covariance into the RSW frame) rebuild the environment from the experiment
config, exactly as the propagation stages do.
"""

import logging
from pathlib import Path

import hydra
from _figure_common import (
    apply_figure_style,
    figure_name,
    output_dir,
    publish_divergence_notice,
    resolve_builder,
    select_matplotlib_backend,
    show_or_serve,
)
from omegaconf import DictConfig, OmegaConf
from tudatpy.astro.time_representation import iso_string_to_epoch_time_object
from tudatpy.estimation import estimation_analysis as est_an

from orbitdet.data import KernelManager
from orbitdet.estimation import (
    fit_parameter_layout,
    parameter_name_overrides,
    read_divergence_report,
)
from orbitdet.reproducibility import enforce_initialization, initialize
from orbitdet.simulation import get_environment
from orbitdet.utility import load_tudat_object
from orbitdet.visualization import (
    CovarianceCorrelationPairGrid,
    CovarianceEllipses,
    ParameterCorrelationHeatmap,
    ParameterHistoryComparison,
    ParameterHistoryPerIteration,
    ResidualRMSPerIteration,
)

logger = logging.getLogger(__name__)


#: Every estimation plotter this script can draw, keyed by the class name a
#: figure config declares with its ``plotter`` key.  Each class takes
#: ``(figure_cfg, estimation_output)`` and its ``.plot()`` publishes the figure.
#: ``CovarianceEllipses`` and ``CovarianceCorrelationPairGrid`` additionally
#: need the system of bodies and runtime context; the script supplies them when
#: ``requires_environment`` is set.
FIGURE_BUILDERS = {
    "ResidualRMSPerIteration": ResidualRMSPerIteration,
    "ParameterCorrelationHeatmap": ParameterCorrelationHeatmap,
    "ParameterHistoryComparison": ParameterHistoryComparison,
    "ParameterHistoryPerIteration": ParameterHistoryPerIteration,
    "CovarianceEllipses": CovarianceEllipses,
    "CovarianceCorrelationPairGrid": CovarianceCorrelationPairGrid,
}

#: Plotters that overlay several estimation outputs on one figure.  They read
#: ``cfg.estimation_outputs`` (a list) and ``cfg.labels`` (one per output)
#: instead of the single ``cfg.estimation_output``.
MULTI_OUTPUT_PLOTTERS = {"ParameterHistoryComparison"}


def _load_estimation_output(cfg: DictConfig) -> est_an.EstimationOutput:
    """Load the serialized estimation output named by ``cfg.estimation_output``."""
    path = cfg.estimation_output
    logger.info("Loading estimation output from %s", path)
    return load_tudat_object(est_an.EstimationOutput, path)


def _load_estimation_outputs(cfg: DictConfig) -> tuple[list, list[str], list[list[str]]]:
    """Load every fit named by ``cfg.estimation_outputs``, with its label and parameters.

    A diverged fit has no parameters to plot, so it is dropped from the overlay -
    and its label and parameter set have to be dropped with it, or every fit after
    it would be mislabelled.  All three lists are positional, so they are
    filtered by the same indices as the outputs.
    """
    paths = [str(path) for path in cfg.estimation_outputs]
    if not paths:
        raise ValueError("cfg.estimation_outputs is empty; nothing to overlay.")

    labels = cfg.get("labels")
    labels = list(labels) if labels is not None else None
    if labels is not None and len(labels) != len(paths):
        # A mismatch is the rule's bug, not the fit's; keep the labels as given
        # so the error surfaces rather than being silently truncated.
        logger.warning(
            "labels has %d entries but %d estimation output(s) were given.",
            len(labels),
            len(paths),
        )

    parameter_sets = cfg.get("parameter_sets")
    parameter_sets = [list(keys) for keys in parameter_sets] if parameter_sets is not None else None
    if parameter_sets is not None and len(parameter_sets) != len(paths):
        logger.warning(
            "parameter_sets has %d entries but %d estimation output(s) were given.",
            len(parameter_sets),
            len(paths),
        )

    outputs = []
    kept_labels = []
    kept_parameter_sets = []
    for index, path in enumerate(paths):
        report = read_divergence_report(Path(path).parent)
        if report is not None:
            logger.warning(
                "Skipping diverged fit at %s: %s",
                path,
                (report.get("exception") or {}).get("message", "unknown error"),
            )
            continue
        logger.info("Loading estimation output from %s", path)
        outputs.append(load_tudat_object(est_an.EstimationOutput, path))
        if labels is not None and index < len(labels):
            kept_labels.append(str(labels[index]))
        if parameter_sets is not None and index < len(parameter_sets):
            kept_parameter_sets.append(parameter_sets[index])

    if not outputs:
        raise ValueError("Every fit named by cfg.estimation_outputs diverged; nothing to overlay.")
    return (
        outputs,
        kept_labels if labels is not None else None,
        kept_parameter_sets if parameter_sets is not None else None,
    )


def _inject_epochs(cfg: DictConfig, ctx) -> None:
    """Attach the run's epochs to the runtime context.

    :func:`orbitdet.reproducibility.initialize` returns a context that only
    carries the reproducibility bookkeeping (commit, output directory, seed).
    The epochs live in the run configuration, so every stage that needs them
    copies them across; the environment builders and the RSW rotation both read
    ``ctx.start_epoch``.
    """
    ctx.start_epoch = iso_string_to_epoch_time_object(cfg.start_date)
    ctx.end_epoch = iso_string_to_epoch_time_object(cfg.end_date)
    ctx.initial_epoch = iso_string_to_epoch_time_object(cfg.initial_epoch)


def _furnish_kernels(cfg: DictConfig) -> None:
    """Furnish SPICE kernels before the environment is built.

    A figure that rotates its covariance into the RSW frame rebuilds the system
    of bodies, which resolves ephemerides from the kernel pool.  Loading is
    cheap and idempotent, so it is done for every environment-needing figure.
    """
    logger.info("Furnishing SPICE kernels...")
    km = KernelManager(cfg)
    km.download_all_kernels()
    km.furnish()


def _needs_derived_parameter_names(builder, cfg: DictConfig) -> bool:
    """Whether the plotter labels parameters the figure config does not name."""
    if not getattr(builder, "uses_parameter_names", False):
        return False
    return cfg.get("parameter_names") is None and cfg.get("parameter_name_overrides") is None


def _with_derived_parameter_names(cfg: DictConfig, builder, fit_dir: Path) -> DictConfig:
    """Return ``cfg`` with the fit's parameter names filled in.

    An ``EstimationOutput`` carries no parameter identifiers, so a figure that
    labels its parameters has to recover them from the fit's saved
    ``config.yaml``.  The parameter set is rebuilt from that config and each
    non-state block is named from
    :data:`~orbitdet.estimation.naming.PARAMETER_DISPLAY_NAMES`.

    The names are injected as ``parameter_name_overrides`` rather than as
    ``parameter_names``, so the plotter keeps its own defaults for the state
    block: those depend on the frame the figure draws in, which the fit's config
    does not know.

    A figure config that already sets ``parameter_names`` or
    ``parameter_name_overrides`` keeps them; the derived names only fill in what
    the config leaves unset.  A fit with no saved config is plotted with the
    plotter's defaults, which is what every figure did before this existed.

    Parameters
    ----------
    cfg : DictConfig
        The run configuration, which is the figure's own config.
    builder : type
        The plotter class, consulted for whether it labels parameters at all.
    fit_dir : Path
        The fit's run directory, holding ``config.yaml`` and the artifact.

    Returns
    -------
    DictConfig
        A writable copy of ``cfg`` with the derived overrides merged in.  The
        original is left untouched because ``initialize`` froze it.
    """
    if not _needs_derived_parameter_names(builder, cfg):
        logger.info(
            "Not deriving parameter names from the fit: the plotter labels no parameters, "
            "or the figure config already names them."
        )
        return cfg

    try:
        layout = fit_parameter_layout(fit_dir)
    except Exception:
        # A figure is a downstream artifact: a fit whose config no longer
        # rebuilds should still be plotted, with the plotter's own labels, and
        # the reason recorded rather than failing the stage.
        logger.warning(
            "Could not rebuild the parameter set of the fit at %s; falling back to the "
            "plotter's default parameter labels.",
            fit_dir,
            exc_info=True,
        )
        return cfg
    if layout is None:
        return cfg

    overrides = parameter_name_overrides(layout)
    if not overrides:
        return cfg

    logger.info(
        "Derived parameter names from %s: %s",
        fit_dir / "config.yaml",
        {index: name for index, name in sorted(overrides.items())},
    )
    # ``initialize`` froze the config, so the overrides go into a copy rather
    # than into the run config itself.
    merged = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    merged.parameter_name_overrides = overrides
    return merged


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="figures/parameter_correlation_heatmap",
)
@enforce_initialization
def main(cfg: DictConfig):
    select_matplotlib_backend()

    # The figure's own config is the run config, so its keys are already at the
    # top level.  The name is the stem of the config file the rule selected.
    name = figure_name()
    figure_cfg = cfg
    builder = resolve_builder(FIGURE_BUILDERS, figure_cfg)

    # The journal style must be applied before any figure is built, so it runs
    # once the figure's own config (which may name a style) is merged in.
    apply_figure_style(cfg, figure_cfg)

    # ``initialize`` writes the run metadata and freezes the config, so it runs
    # after the figure config has been merged in.
    ctx = initialize(cfg)

    # An overlay drops the diverged fits and draws the rest, so it is handled
    # before the single-output divergence check below.
    if figure_cfg.get("plotter") in MULTI_OUTPUT_PLOTTERS:
        logger.info("Plotting figure '%s'...", name)
        outputs, labels, parameter_sets = _load_estimation_outputs(cfg)
        builder(figure_cfg, outputs, labels, parameter_sets).plot()
        logger.info("Figure '%s' written to %s", name, output_dir())
        show_or_serve(cfg)
        return

    # A diverged fit leaves no artifact, only a sidecar saying so.  The rule
    # still declares a PDF, so a placeholder figure carrying the reason is
    # written instead of failing the stage.
    report = read_divergence_report(Path(cfg.estimation_output).parent)
    if report is not None:
        publish_divergence_notice(cfg, report)
        return

    estimation_output = _load_estimation_output(cfg)

    logger.info("Plotting figure '%s'...", name)
    fit_dir = Path(cfg.estimation_output).parent
    if getattr(builder, "requires_environment", False):
        # The RSW-frame plotters rebuild the system of bodies, so they need the
        # epochs on the context and the kernels in the pool first.
        _inject_epochs(cfg, ctx)
        _furnish_kernels(cfg)
        bodies = get_environment(cfg, ctx)
        # The fit's parameter set is rebuilt from its own saved config, so the
        # labels describe the parameters that fit estimated rather than the ones
        # the figure's config happens to name.
        figure_cfg = _with_derived_parameter_names(figure_cfg, builder, fit_dir)
        builder(figure_cfg, estimation_output, bodies, ctx).plot()
    else:
        # A figure that labels parameters but names none gets them from the fit,
        # which needs the kernels the parameter-set rebuild resolves ephemerides
        # from.
        if _needs_derived_parameter_names(builder, figure_cfg):
            _furnish_kernels(cfg)
        figure_cfg = _with_derived_parameter_names(figure_cfg, builder, fit_dir)
        builder(figure_cfg, estimation_output).plot()
    logger.info("Figure '%s' written to %s", name, output_dir())

    show_or_serve(cfg)


if __name__ == "__main__":
    main()
