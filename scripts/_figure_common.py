"""Shared plumbing for the per-family figure scripts.

Each ``plot_*_figure.py`` script draws exactly one figure per process from a
saved artifact.  They all share the same skeleton:

* pick a matplotlib backend (interactive when a display exists, else WebAgg),
* load the artifact(s) the figure needs,
* build the plotter and publish it.

The figure's own config *is* the run config: each figure file under
``conf/figures/`` (or ``conf/chapter_*/fig_*.yaml``) is a Hydra root config, so
the rules select it with ``--config-name`` and its keys arrive at the top level.
There is no second layer to merge and no ``cfg.figures`` namespace.

This module holds the parts that do not depend on the artifact type.  The
artifact loading and the figure registry stay in each script, because they are
what actually differ between the residual, estimation and simulation families.
"""

from __future__ import annotations

import logging
import os
import pickle
import sys
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


def select_matplotlib_backend() -> None:
    """Pick an interactive backend when a display exists, else WebAgg.

    Mirrors the selection used by the other plotting scripts so a figure run
    from a terminal behaves the same as one run from the debugger.
    """
    display = os.environ.get("DISPLAY")
    is_headless_display = display in (":99", "localhost:99", "127.0.0.1:99")

    matplotlib.rcParams["webagg.port"] = 8988
    matplotlib.rcParams["webagg.open_in_browser"] = False

    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY") or is_headless_display:
        matplotlib.use("WebAgg", force=True)
    elif display or os.environ.get("WAYLAND_DISPLAY"):
        try:
            matplotlib.use("QtAgg", force=True)
        except Exception:
            matplotlib.use("TkAgg", force=True)
    else:
        matplotlib.use("WebAgg", force=True)


def apply_figure_style(cfg: DictConfig, figure_cfg: DictConfig | None = None) -> str:
    """Apply the journal style named by the figure config, or the default.

    The style is read from ``figure_cfg.style`` (the figure's own block) and
    falls back to :data:`~orbitdet.visualization.style.DEFAULT_STYLE`.  It is
    applied once per process, before any figure is built, so every figure in a
    run shares one typographic style.

    Parameters
    ----------
    cfg : DictConfig
        The run configuration, consulted for a top-level ``figure_style``.
    figure_cfg : DictConfig, optional
        The figure's own config block, whose ``style`` key takes precedence.

    Returns
    -------
    str
        The style name that was applied.
    """
    from orbitdet.visualization.style import apply_style

    style = None
    if figure_cfg is not None:
        style = figure_cfg.get("style")
    if style is None:
        style = cfg.get("figure_style")

    return apply_style(style)


def figure_name() -> str:
    """Return the stem of the figure config this run was started with.

    The figure's name is the stem of its config file, so a rule only has to name
    the file.  Hydra records the composed config name, which is the path under
    ``conf/`` without the ``.yaml`` suffix.
    """
    config_name = HydraConfig.get().job.config_name
    if not config_name:
        raise RuntimeError(
            "Hydra did not record a config name, so the figure cannot be named. "
            "Run the script through its @hydra.main entry point."
        )
    return Path(config_name).stem


def resolve_builder(registry: dict, figure_cfg):
    """Return the plotter class declared by the figure config.

    The figure config names its plotter with a ``plotter`` key (e.g.
    ``plotter: "Residuals"``).  This is what lets one config file per figure
    instance (``prefit_residuals_spice``, ``postfit_residuals``, ...) share a
    single plotter class without a hand-maintained name -> class registry.

    Parameters
    ----------
    registry : dict
        Maps plotter class name to the class, e.g. ``{"Residuals": Residuals}``.
    figure_cfg : DictConfig
        The figure's own config block, which must carry a ``plotter`` key.

    Returns
    -------
    type
        The plotter class to instantiate.
    """
    plotter_name = figure_cfg.get("plotter")
    if plotter_name is None:
        raise ValueError(
            "Figure config has no 'plotter' key. Add e.g. 'plotter: \"Residuals\"' "
            f"to the config. Available plotters: {sorted(registry)}."
        )
    builder = registry.get(plotter_name)
    if builder is None:
        raise ValueError(f"Unknown plotter '{plotter_name}'. Available: {sorted(registry)}.")
    return builder


def running_under_snakemake() -> bool:
    """Whether this process was launched by a Snakemake job.

    Snakemake does not export a marker variable of its own, so detection uses
    the two signals that are actually available:

    * ``SNAKEMAKE_*`` environment variables, in case a future version adds one;
    * a non-tty stdout.  Every rule in this project redirects the stage's output
      to its log file (``> {log} 2>&1``), so a job's stdout is never a terminal
      while an interactive run's is.

    The second signal is the one that fires today.  It is also why a manually
    piped run is treated as non-interactive, which is the desired behaviour:
    there is no display to show a figure on.
    """
    if any(key.startswith("SNAKEMAKE_") for key in os.environ):
        return True
    return not sys.stdout.isatty()


def show_or_serve(cfg: DictConfig | None = None) -> None:
    """Show the figure interactively, or log where to find it.

    A figure is only shown when the run is interactive.  Under Snakemake the
    figure has already been written to the run directory, and blocking on
    ``plt.show()`` would hang the job until the window is closed.

    ``figure_show`` in the run config overrides the detection: ``true`` always
    shows, ``false`` never does.
    """
    override = None if cfg is None else cfg.get("figure_show")
    if override is not None:
        if not bool(override):
            logger.info("figure_show is false; not opening the figure.")
            return
    elif running_under_snakemake():
        logger.info("Non-interactive run; not opening the figure.")
        return

    backend = plt.get_backend().lower()
    if backend == "webagg":
        logger.info("Open the interactive plot at http://localhost:8988")
    elif backend not in ("agg",) and "inline" not in backend:
        plt.show(block=True)


def output_dir() -> str:
    """Return the Hydra run directory the figure was written to."""
    return HydraConfig.get().runtime.output_dir


def figure_output_stem(cfg: DictConfig) -> str:
    """Return the stem the figure's files are written under.

    The rule supplies ``output_file`` as a Hydra override, which is what the
    plotters use.  A standalone run that names none falls back to the config's
    own stem, which is what :func:`figure_name` returns.
    """
    output_file = cfg.get("output_file")
    if output_file:
        return Path(str(output_file)).stem
    return figure_name()


def publish_divergence_notice(cfg: DictConfig, report: dict) -> Path:
    """Write a placeholder figure explaining that the fit diverged.

    A diverged fit leaves no artifact, so there is nothing to plot.  The rule
    still declares a PDF, and a zero-byte file would be a lie, so this writes a
    real one-page figure carrying the reason instead.  The figure is a valid PDF
    that can be opened and read, and it says why it is empty.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own config, used for the output stem.
    report : dict
        The divergence sidecar, as returned by
        :func:`orbitdet.estimation.divergence.read_divergence_report`.

    Returns
    -------
    Path
        The PDF that was written.
    """
    stem = figure_output_stem(cfg)
    directory = Path(output_dir())
    directory.mkdir(parents=True, exist_ok=True)

    exception = report.get("exception") or {}
    solver_log = report.get("solver_log") or {}
    lines = [
        "Estimation diverged",
        "",
        f"{exception.get('type', 'unknown error')}",
        _wrap(str(exception.get("message", "")), 78),
        "",
        f"Iterations completed: {solver_log.get('n_iterations', 'unknown')}",
        f"Last residual: {solver_log.get('last_residual', 'unknown')}",
        "",
        "The estimated parameters are not separately observable from these",
        "observations, so the least-squares step diverged and the resulting",
        "parameters could not be propagated.  There is no fit to plot.",
    ]

    fig = plt.figure(figsize=(8.27, 5.85))
    fig.text(
        0.5,
        0.5,
        "\n".join(lines),
        ha="center",
        va="center",
        family="monospace",
        fontsize=9,
        wrap=True,
    )
    fig.tight_layout()

    pdf_path = directory / f"{stem}.pdf"
    fig.savefig(pdf_path)
    with (directory / f"{stem}.fig").open("wb") as handle:
        pickle.dump(fig, handle, protocol=pickle.HIGHEST_PROTOCOL)
    plt.close(fig)

    logger.warning("Fit diverged; wrote a placeholder figure to %s", pdf_path)
    return pdf_path


def _wrap(text: str, width: int) -> str:
    """Wrap *text* to *width* characters, preserving existing line breaks."""
    return "\n".join(
        textwrap.fill(line, width) if line.strip() else line for line in text.splitlines()
    )


__all__ = [
    "apply_figure_style",
    "figure_name",
    "figure_output_stem",
    "output_dir",
    "publish_divergence_notice",
    "resolve_builder",
    "running_under_snakemake",
    "select_matplotlib_backend",
    "show_or_serve",
]
