"""Draw the parameter update history of a parameter sweep, one panel per parameter.

:class:`~orbitdet.visualization.parameter_history_per_iteration.ParameterHistoryPerIteration`
draws one fit's parameter history.  A parameter sweep produces a whole family of
fits - one per combination of estimated parameters - and the interesting question
is not what one fit did but how the family behaved: which combinations converge
smoothly, which oscillate, and which never settle.

This plotter answers that with a grid of panels, **one panel per parameter**, and
one curve per fit inside each panel.  A fit that does not estimate a parameter
simply has no curve in that panel, and a parameter that no fit estimates gets no
panel at all.

Why one panel per parameter
---------------------------
Overlaying every parameter of every fit on one axes does not work.  A parameter
vector mixes quantities with wildly different magnitudes - a position is ~1e8 m,
a velocity ~1e3 m/s, a gravitational parameter ~1e10 m^3/s^2 - and a single
diverging parameter sets the axis range for all of them, collapsing every other
curve onto a flat line at zero.  One panel per parameter gives each parameter its
own scale, so a panel that explodes is visibly one parameter's problem instead of
hiding the rest.

The panels therefore do **not** share a y axis.  They do share the x axis, since
every fit is plotted against the same iteration index.

Encodings
---------
colour and marker shape
    one colour and one marker per estimation, so a fit can be followed across
    every panel.  Both are needed: a sweep has more fits than a qualitative
    palette has colours, so the colour repeats and the marker disambiguates.
panel title
    the parameter's name, from ``parameter_blocks`` in the figure config.

Which parameters a fit estimates
--------------------------------
The rule passes ``parameter_sets``: one list of enabled configuration keys per
fit, in the order the fits are passed.  ``parameter_blocks`` maps each key to the
names of the scalars it contributes, in parameter-vector order (the initial state
first, then the scalar parameters, then the vector parameters - TudatPy's
ordering, not the configuration's).  A fit's names are the concatenation of its
enabled blocks in that declared order, which is checked against the number of
rows in its history: a mismatch means the config and the fit disagree, and the
plotter falls back to ``parameter_names`` rather than mislabelling a curve.

Normalisation
-------------
A parameter vector mixes quantities with wildly different magnitudes, so plotting
the raw values would let one parameter set the scale for all of them.  The
default is therefore ``normalize: "fraction_of_update"``, which plots each
parameter's progress towards its own final value::

    (p_i - p_0) / (p_final - p_0)

That is dimensionless, bounded, and directly answers "how was this parameter's
total update distributed across the iterations?" - a curve that rises smoothly
to 1 converged, one that overshoots and comes back oscillated, one that stays
near 0 never moved.

Why not relative-to-initial
---------------------------
``normalize: "relative_change"`` (``(p - p0) / p0``) is also available, but it is
unusable for this sweep: a spherical-harmonic coefficient that starts at ``1e-5``
moves by ``1e34`` times its initial value, while the state moves by tens.  One
such parameter sets the axis range and every other curve collapses onto zero.
``fraction_of_update`` has no such failure mode because it divides by the
parameter's own total change rather than by its initial magnitude.

``normalize: "ratio"`` gives ``p / p0`` (1 = initial) and ``normalize: "none"``
the raw values, both for the case where every parameter is comparable.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from tudatpy.estimation import estimation_analysis as est_an

from orbitdet.visualization.base import (
    _set_suptitle,
    add_figure_legend,
    finalize_layout,
    legend_enabled,
)
from orbitdet.visualization.estimation_base import EstimationPlot, _cfg_get
from orbitdet.visualization.palettes import palette

logger = logging.getLogger(__name__)

__all__ = ["ParameterHistoryComparison", "MARKERS", "DEFAULT_PARAMETER_NAMES"]

#: Marker shapes cycled through for successive estimations.  Chosen so the first
#: few are distinguishable in black and white, since the shape is the only
#: encoding that separates the fits once the palette has cycled.
MARKERS: list[str] = ["o", "s", "D", "^", "v", "<", ">", "P", "X", "*", "h", "p"]

#: Names used when the config supplies none: the Cartesian state of the body
#: whose initial state is estimated, in the inertial frame.  TudatPy puts the
#: state block first, so these are the first six rows of every sweep fit.
DEFAULT_PARAMETER_NAMES: tuple[str, ...] = ("x", "y", "z", "v_x", "v_y", "v_z")

#: Supported ``normalize`` modes.
_NORMALIZE_MODES = ("fraction_of_update", "relative_change", "ratio", "none")


def _relative_change(history: np.ndarray) -> np.ndarray:
    """Return ``(p - p0) / p0`` per parameter, with a safe denominator.

    A parameter whose initial value is zero (a pole rate that starts at zero, an
    offset that is exactly zero) cannot be normalised multiplicatively.  Those
    rows are left as the raw difference rather than divided by zero, so the curve
    still shows the update in the parameter's own units instead of vanishing.
    """
    reference = history[:, 0]
    safe = np.where(np.abs(reference) > 0.0, reference, 1.0)
    return (history - reference[:, np.newaxis]) / safe[:, np.newaxis]


def _fraction_of_update(history: np.ndarray) -> np.ndarray:
    """Return each parameter's progress towards its own final value.

    ``(p_i - p_0) / (p_final - p_0)`` is 0 at the initial value and 1 at the
    final one, so the curve shows how the total update was distributed across
    the iterations.  A parameter that did not move at all has a zero
    denominator; its row is returned as zeros rather than as NaN, because "this
    parameter never changed" is a real result and should read as a flat line on
    the axis, not as a gap.
    """
    reference = history[:, 0]
    total = history[:, -1] - reference
    safe = np.where(np.abs(total) > 0.0, total, 1.0)
    fraction = (history - reference[:, np.newaxis]) / safe[:, np.newaxis]
    # A parameter with no total change is identically zero, not a scaled copy of
    # whatever rounding noise the solver left behind.
    fraction[np.abs(total) == 0.0, :] = 0.0
    return fraction


def _ratio(history: np.ndarray) -> np.ndarray:
    """Return ``p / p0`` per parameter, with a safe denominator."""
    reference = history[:, 0]
    safe = np.where(np.abs(reference) > 0.0, reference, 1.0)
    return history / safe[:, np.newaxis]


def _normalize(history: np.ndarray, mode: str) -> np.ndarray:
    """Apply the configured normalisation to a parameter history."""
    if mode == "fraction_of_update":
        return _fraction_of_update(history)
    if mode == "relative_change":
        return _relative_change(history)
    if mode == "ratio":
        return _ratio(history)
    return history


class ParameterHistoryComparison(EstimationPlot):
    """Draw one panel per parameter, with one curve per estimation in each panel.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/parameter_sweeps/<name>.yaml``).
        Read keys: ``parameter_blocks``, ``parameter_names``, ``parameter_sets``,
        ``normalize``, ``figure.paper_size``, ``figure.ncols``,
        ``styling.palette``, ``styling.marker_size``, ``styling.line_width``,
        ``styling.alpha``, ``legend.*``.
        ``styling.palette`` defaults to ``"tol_muted"`` rather than to the
        journal default, because the colour carries the fit identity and a
        single-colour palette would make the figure unreadable.
    estimation_outputs : list[est_an.EstimationOutput]
        The fits to overlay, in plotting order.  They may estimate different
        parameter sets; each is drawn over its own history length.
    labels : list[str] | None
        Legend label per fit, in the same order.  Defaults to ``Fit 0``,
        ``Fit 1``, ...
    parameter_sets : list[list[str]] | None
        Enabled configuration keys per fit, in the same order.  Used with
        ``parameter_blocks`` to name each fit's rows.

    Raises
    ------
    ValueError
        If ``labels`` or ``parameter_sets`` does not have one entry per fit, or
        ``normalize`` is not a supported mode.
    """

    def __init__(
        self,
        cfg: DictConfig,
        estimation_outputs: list[est_an.EstimationOutput],
        labels: list[str] | None = None,
        parameter_sets: list[list[str]] | None = None,
    ):
        if not estimation_outputs:
            raise ValueError("estimation_outputs must be a non-empty list.")
        # The base class wants a single output; the first supplies the output
        # name and the figure size, exactly as the multi-result simulation
        # plotters do.
        super().__init__(cfg, estimation_outputs[0])
        self.estimation_outputs = list(estimation_outputs)
        self.labels = (
            list(labels)
            if labels is not None
            else [f"Fit {index}" for index in range(len(self.estimation_outputs))]
        )
        if len(self.labels) != len(self.estimation_outputs):
            raise ValueError(
                f"labels has {len(self.labels)} entries but "
                f"{len(self.estimation_outputs)} estimation output(s) were given."
            )
        self.parameter_sets = (
            None if parameter_sets is None else [list(keys) for keys in parameter_sets]
        )
        if self.parameter_sets is not None and len(self.parameter_sets) != len(
            self.estimation_outputs
        ):
            raise ValueError(
                f"parameter_sets has {len(self.parameter_sets)} entries but "
                f"{len(self.estimation_outputs)} estimation output(s) were given."
            )

    # -- Configuration --------------------------------------------------

    @property
    def normalize(self) -> str:
        """How the parameter values are normalised, from the config."""
        mode = str(_cfg_get(self.cfg, "normalize", default="fraction_of_update"))
        if mode not in _NORMALIZE_MODES:
            raise ValueError(
                f"Unknown normalize mode '{mode}'; expected one of {list(_NORMALIZE_MODES)}."
            )
        return mode

    @property
    def y_scale(self) -> str:
        """The y-axis scale, from the config.

        ``"linear"`` (the default) suits ``fraction_of_update``, whose values are
        bounded.  ``"symlog"`` is what ``relative_change`` needs, because those
        values span many orders of magnitude and a linear axis would show one
        spike and a flat line at zero.  ``"log"`` only when every value is
        strictly positive.
        """
        scale = str(_cfg_get(self.cfg, "axes", "y_scale", default="linear"))
        if scale not in ("linear", "symlog", "log"):
            raise ValueError(f"Unknown y_scale '{scale}'; expected 'linear', 'symlog' or 'log'.")
        return scale

    def _parameter_blocks(self) -> DictConfig | None:
        """Return the configured ``key -> names`` mapping, if any."""
        return _cfg_get(self.cfg, "parameter_blocks", default=None)

    def _parameter_names(self, fit_index: int, n_params: int) -> list[str]:
        """Resolve the name of every row in one fit's parameter history.

        ``parameter_blocks`` maps a configuration key to the names of the scalars
        it contributes, in parameter-vector order.  A fit's names are the
        concatenation of its enabled blocks in that declared order, which is why
        the mapping - not the sweep CSV's column order - decides the order: the
        CSV is in configuration order, and TudatPy reorders scalars before
        vectors.

        The expansion is checked against the fit's history length.  A mismatch
        means the config and the fit disagree about the parameter set, so the
        flat ``parameter_names`` list is used instead of mislabelling a curve.
        """
        blocks = self._parameter_blocks()
        keys = None if self.parameter_sets is None else self.parameter_sets[fit_index]
        if blocks is not None and keys is not None:
            enabled = set(keys)
            names = [name for key, block in blocks.items() if key in enabled for name in block]
            if len(names) == n_params:
                return names
            logger.warning(
                "ParameterHistoryComparison: fit '%s' has %d parameters but its configured "
                "parameter blocks describe %d; falling back to parameter_names.",
                self.labels[fit_index],
                n_params,
                len(names),
            )

        configured = _cfg_get(self.cfg, "parameter_names", default=None)
        names = list(configured) if configured is not None else list(DEFAULT_PARAMETER_NAMES)
        if len(names) < n_params:
            names += [f"p{index}" for index in range(len(names), n_params)]
        return names[:n_params]

    def _panel_order(self) -> list[str]:
        """Return the parameter names in the order the panels should appear.

        The declared block order is authoritative, so the panels follow the
        parameter vector rather than the order the fits happen to be passed in.
        Names are deduplicated: the two libration orders share their dominant
        term, so ``alpha_1`` is one parameter estimated by two different blocks
        and belongs in one panel, not two.
        """
        blocks = self._parameter_blocks()
        if not blocks:
            return []
        return list(dict.fromkeys(name for block in blocks.values() for name in block))

    def _legend_labels(self) -> list[str]:
        """Return one legend label per fit.

        ``parameter_labels`` maps a configuration key to a short display name, so
        the legend reads ``state + Pole + Libr. 1`` instead of repeating the raw
        configuration keys.  The rule's ``labels`` are the fallback: they are
        descriptive but long, and a sweep has enough fits that a long label per
        fit makes the legend taller than the panels.
        """
        configured = _cfg_get(self.cfg, "parameter_labels", default=None)
        if configured is None or self.parameter_sets is None:
            return list(self.labels)
        return [
            " + ".join(str(_cfg_get(configured, key, default=key)) for key in keys) or "state only"
            for keys in self.parameter_sets
        ]

    # -- Figure ---------------------------------------------------------

    def _make_figure(self):
        plot_cfg = self.cfg
        mode = self.normalize

        # Colour encodes the fit here, so the figure needs a qualitative palette.
        # The journal default is a single black, which is right for a one-series
        # figure and useless here, so an unset palette falls back to a
        # colourblind-safe set rather than to the default.
        colors = palette(_cfg_get(plot_cfg, "styling", "palette", default="tol_muted"))
        marker_size = float(_cfg_get(plot_cfg, "styling", "marker_size", default=3.0))
        line_width = float(_cfg_get(plot_cfg, "styling", "line_width", default=1.0))
        alpha = float(_cfg_get(plot_cfg, "styling", "alpha", default=0.8))

        # One name per row per fit, then the panels: every parameter any fit
        # estimates, in parameter-vector order.  A parameter no fit estimates
        # gets no panel, which is what keeps a sweep's figure free of empty axes.
        names_per_fit: list[list[str]] = []
        values_per_fit: list[np.ndarray | None] = []
        for fit_index, (output, label) in enumerate(
            zip(self.estimation_outputs, self.labels, strict=True)
        ):
            history = np.asarray(output.parameter_history, dtype=float)
            names_per_fit.append(self._parameter_names(fit_index, history.shape[0]))
            if history.ndim != 2 or history.shape[1] == 0:
                logger.warning(
                    "ParameterHistoryComparison: fit '%s' has no parameter history; skipping.",
                    label,
                )
                values_per_fit.append(None)
                continue
            values_per_fit.append(_normalize(history, mode))

        estimated = {name for names in names_per_fit for name in names}
        panels = [name for name in self._panel_order() if name in estimated]
        # Names the blocks do not describe keep the order they were first seen
        # in, so a misconfigured fit is still visible instead of silently dropped.
        panels += [
            name
            for name in dict.fromkeys(name for names in names_per_fit for name in names)
            if name not in panels
        ]
        if not panels:
            raise ValueError("No parameter history to plot; every fit has an empty history.")

        ncols = max(1, int(_cfg_get(plot_cfg, "figure", "ncols", default=4)))
        nrows = -(-len(panels) // ncols)

        fig_w, fig_h = self._figure_size()
        # Constrained layout is what reserves room for the outside legend and the
        # figure-level axis labels; it is requested explicitly so the figure does
        # not depend on the journal style having turned it on.
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(fig_w, fig_h),
            sharex=True,
            squeeze=False,
            layout="constrained",
        )
        flat = axes.ravel()
        for ax in flat[len(panels) :]:
            ax.set_visible(False)

        scale = self.y_scale
        linthresh = float(_cfg_get(plot_cfg, "axes", "linthresh", default=1.0))

        for panel_index, name in enumerate(panels):
            ax = flat[panel_index]
            ax.set_title(name)
            ax.grid(True, alpha=0.3, which="both")
            if scale == "symlog":
                # A decade of linearity around zero keeps the small, converging
                # parameters visible instead of collapsing them onto the axis.
                ax.set_yscale("symlog", linthresh=linthresh)
            elif scale != "linear":
                ax.set_yscale(scale)

            for fit_index, values in enumerate(values_per_fit):
                names = names_per_fit[fit_index]
                if values is None or name not in names:
                    # This fit does not estimate this parameter; the panel simply
                    # has no curve for it.
                    continue
                ax.plot(
                    np.arange(values.shape[1]),
                    values[names.index(name)],
                    color=colors[fit_index % len(colors)],
                    marker=MARKERS[fit_index % len(MARKERS)],
                    markersize=marker_size,
                    linewidth=line_width,
                    alpha=alpha,
                )

        # ``sharex`` hides the x tick labels on every row but the last; when the
        # last row is entirely empty the labels would vanish, so they are turned
        # back on for the last row that has a panel.  The x label goes on those
        # axes rather than on the figure: a figure-level label is placed below
        # the outside legend, where it would be drawn on top of it.
        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Iteration")
        last_row = (len(panels) - 1) // ncols
        for ax in flat[last_row * ncols : (last_row + 1) * ncols]:
            ax.xaxis.set_tick_params(labelbottom=True)
            if x_label:
                ax.set_xlabel(str(x_label))

        fig.supylabel(self._y_label(mode))
        _set_suptitle(fig, _cfg_get(plot_cfg, "titles", "suptitle", default=""))

        if legend_enabled(self.cfg):
            if len(self.labels) > len(colors):
                logger.warning(
                    "ParameterHistoryComparison: %d fits but the palette has %d colours; "
                    "colours will repeat and the marker shape separates them.",
                    len(self.labels),
                    len(colors),
                )
            legend_labels = self._legend_labels()
            handles = [
                Line2D(
                    [],
                    [],
                    color=colors[index % len(colors)],
                    marker=MARKERS[index % len(MARKERS)],
                    markersize=marker_size + 1.0,
                    linewidth=line_width,
                    linestyle="-",
                    label=label,
                )
                for index, label in enumerate(legend_labels)
            ]
            add_figure_legend(
                fig,
                handles,
                legend_labels,
                self.cfg,
                extra_kwargs={
                    "title": _cfg_get(self.cfg, "legend", "title", default="Estimation"),
                    "title_fontsize": "small",
                },
            )

        finalize_layout(fig)
        return fig, axes

    def _y_label(self, mode: str) -> str:
        """Return the y-axis label for the normalisation mode."""
        configured = _cfg_get(self.cfg, "axes", "y_label", default=None)
        if configured:
            return str(configured)
        if mode == "fraction_of_update":
            return "Fraction of total update"
        if mode == "relative_change":
            return "Relative change from initial value"
        if mode == "ratio":
            return "Parameter value relative to initial"
        return "Parameter value"
