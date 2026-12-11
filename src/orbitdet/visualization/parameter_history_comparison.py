"""Overlay the parameter update history of several estimations on one figure.

:class:`~orbitdet.visualization.parameter_history_per_iteration.ParameterHistoryPerIteration`
draws one fit's parameter history.  A parameter sweep produces a whole family of
fits - one per combination of estimated parameters - and the interesting question
is not what one fit did but how the family behaved: which combinations converge
smoothly, which oscillate, and which never settle.

This plotter answers that by overlaying every fit of a sweep on one axes, with
two independent encodings:

colour
    one colour per parameter, so the same parameter is the same colour in every
    fit.  The colour is keyed on the parameter's *index* in the parameter vector,
    which is what makes the overlay readable: TudatPy always puts the initial
    state first, so index 0 is ``x`` in every fit of a sweep.
marker shape
    one shape per estimation, so a fit can be followed across all its parameters.

The two encodings get one legend each, because a single legend mixing colours
and shapes would be unreadable at this density.

Normalisation
-------------
A parameter vector mixes quantities with wildly different magnitudes - a
position is ~1e8 m, a velocity ~1e3 m/s, a gravitational parameter ~1e10 m^3/s^2
- so plotting the raw values would let one parameter set the scale for all of
them.  The default is therefore ``normalize: "fraction_of_update"``, which plots
each parameter's progress towards its own final value::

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

from orbitdet.visualization.estimation_base import EstimationPlot, _cfg_get
from orbitdet.visualization.palettes import palette

logger = logging.getLogger(__name__)

__all__ = ["ParameterHistoryComparison", "MARKERS", "DEFAULT_PARAMETER_NAMES"]

#: Marker shapes cycled through for successive estimations.  Chosen so the first
#: few are distinguishable in black and white, since the shape is the only
#: encoding that separates the fits.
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


class ParameterHistoryComparison(EstimationPlot):
    """Overlay the parameter history of several estimations, one colour per parameter.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/parameter_sweeps/<name>.yaml``).
        Read keys: ``parameter_names``, ``normalize``, ``y_label``,
        ``figure.paper_size``, ``styling.palette``, ``styling.marker_size``,
        ``styling.line_width``, ``styling.alpha``, ``legend.*``.
        ``styling.palette`` defaults to ``"tol_muted"`` rather than to the
        journal default, because the colour carries the parameter identity and a
        single-colour palette would make the figure unreadable.
    estimation_outputs : list[est_an.EstimationOutput]
        The fits to overlay, in plotting order.  They may estimate different
        parameter sets; each is drawn over its own history length.
    labels : list[str] | None
        Legend label per fit, in the same order.  Defaults to ``Fit 0``,
        ``Fit 1``, ...

    Raises
    ------
    ValueError
        If ``labels`` does not have one entry per fit, or ``normalize`` is not a
        supported mode.
    """

    def __init__(
        self,
        cfg: DictConfig,
        estimation_outputs: list[est_an.EstimationOutput],
        labels: list[str] | None = None,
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

    def _parameter_names(self, label: str, n_params: int) -> list[str]:
        """Resolve the parameter names for one fit.

        ``parameter_names`` in the config is either a single list applied to
        every fit, or a mapping from fit label to list.  The mapping form exists
        because a sweep's fits estimate different parameter sets: the gravity
        group's seventh parameter is ``triton_GM`` in one fit and ``neptune_GM``
        in another, so one list cannot name both.

        Names are padded with ``p<i>`` when the fit has more parameters than the
        config names, which is the honest outcome for a fit whose extra
        parameters the config does not describe.
        """
        configured = _cfg_get(self.cfg, "parameter_names", default=None)
        if configured is not None and hasattr(configured, "keys"):
            # A mapping keyed by fit label; fall back to the default list for a
            # fit the config does not name.
            names = list(_cfg_get(configured, label, default=DEFAULT_PARAMETER_NAMES))
        elif configured is not None:
            names = list(configured)
        else:
            names = list(DEFAULT_PARAMETER_NAMES)

        if len(names) < n_params:
            names += [f"p{index}" for index in range(len(names), n_params)]
        return names[:n_params]

    # -- Figure ---------------------------------------------------------

    def _make_figure(self):
        plot_cfg = self.cfg
        mode = self.normalize

        # This figure encodes the parameter in the colour, so it needs a
        # qualitative palette.  The journal default is a single black, which is
        # right for a one-series figure and useless here, so an unset palette
        # falls back to a colourblind-safe set rather than to the default.
        colors = palette(_cfg_get(plot_cfg, "styling", "palette", default="tol_muted"))
        marker_size = float(_cfg_get(plot_cfg, "styling", "marker_size", default=3.0))
        line_width = float(_cfg_get(plot_cfg, "styling", "line_width", default=1.0))
        alpha = float(_cfg_get(plot_cfg, "styling", "alpha", default=0.8))

        fig_w, fig_h = self._figure_size()
        # The two legends are placed at explicit offsets below the axes, which
        # constrained layout would override - and the journal style turns
        # constrained layout on globally.  A scoped rc_context disables it for
        # this figure only, so the rest of the run keeps the journal layout.
        with plt.rc_context({"figure.constrained_layout.use": False}):
            fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        # The widest parameter vector decides how many colours the parameter
        # legend needs; a fit with fewer parameters simply uses a prefix of them.
        n_colors = max(
            int(np.asarray(output.parameter_history).shape[0]) for output in self.estimation_outputs
        )
        if n_colors > len(colors):
            logger.warning(
                "ParameterHistoryComparison: %d parameters but the palette has %d "
                "colours; colours will repeat.",
                n_colors,
                len(colors),
            )

        # One entry per parameter index, named from the first fit that has it.
        # A sweep's fits share the state prefix, so this names the common
        # parameters correctly and the extras from whichever fit defines them.
        parameter_names: list[str] = []
        for index in range(n_colors):
            name = f"p{index}"
            for output, label in zip(self.estimation_outputs, self.labels, strict=True):
                history = np.asarray(output.parameter_history, dtype=float)
                if history.shape[0] > index:
                    name = self._parameter_names(label, history.shape[0])[index]
                    break
            parameter_names.append(name)

        for fit_index, (output, label) in enumerate(
            zip(self.estimation_outputs, self.labels, strict=True)
        ):
            history = np.asarray(output.parameter_history, dtype=float)
            if history.ndim != 2 or history.shape[1] == 0:
                logger.warning(
                    "ParameterHistoryComparison: fit '%s' has no parameter history; skipping.",
                    label,
                )
                continue

            if mode == "fraction_of_update":
                values = _fraction_of_update(history)
            elif mode == "relative_change":
                values = _relative_change(history)
            elif mode == "ratio":
                values = _ratio(history)
            else:
                values = history

            marker = MARKERS[fit_index % len(MARKERS)]
            iterations = np.arange(history.shape[1])
            for parameter_index in range(history.shape[0]):
                ax.plot(
                    iterations,
                    values[parameter_index],
                    color=colors[parameter_index % len(colors)],
                    marker=marker,
                    markersize=marker_size,
                    linewidth=line_width,
                    alpha=alpha,
                )

        ax.set_xlabel(_cfg_get(plot_cfg, "axes", "x_label", default="Iteration"))
        ax.set_ylabel(self._y_label(mode))
        ax.set_title(_cfg_get(plot_cfg, "titles", "suptitle", default=""))

        scale = self.y_scale
        if scale != "linear":
            ax.set_yscale(scale)
            if scale == "symlog":
                # A decade of linearity around zero keeps the small, converging
                # parameters visible instead of collapsing them onto the axis.
                ax.set_yscale(
                    "symlog",
                    linthresh=float(_cfg_get(plot_cfg, "axes", "linthresh", default=1.0)),
                )
        ax.grid(True, alpha=0.3, which="both")

        # Two legends: colour identifies the parameter, shape the estimation.
        # They are separate because a combined legend would need one entry per
        # (parameter, fit) pair, which is unreadable at sweep density.
        parameter_handles = [
            Line2D(
                [],
                [],
                color=colors[index % len(colors)],
                marker="o",
                markersize=marker_size + 1.0,
                linewidth=line_width,
                label=parameter_names[index],
            )
            for index in range(n_colors)
        ]
        estimation_handles = [
            Line2D(
                [],
                [],
                color="0.35",
                marker=MARKERS[index % len(MARKERS)],
                markersize=marker_size + 1.0,
                linewidth=line_width,
                linestyle="-",
                label=label,
            )
            for index, label in enumerate(self.labels)
        ]

        self._stacked_legends(fig, parameter_handles, estimation_handles)
        return fig, ax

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

    def _stacked_legends(self, fig, parameter_handles, estimation_handles) -> None:
        """Draw the parameter and estimation legends stacked below the axes.

        Matplotlib does not stack two legends that share an ``outside`` anchor -
        the second is drawn on top of the first - so the two are placed at
        explicit figure-fraction offsets instead.  That means the layout cannot
        be left to constrained layout, which would not reserve room for them:
        the axes are shrunk by hand and the legends are anchored in the space
        that frees up.

        The offsets are fractions of the figure height, measured from the bottom.
        The parameter legend sits above the estimation legend, matching the order
        the two encodings are described in.
        """
        ncols = int(_cfg_get(self.cfg, "legend", "ncols", default=4))
        # Reserve the bottom of the figure for the two legends.  The fraction is
        # configurable because it depends on how many entries each legend holds.
        bottom = float(_cfg_get(self.cfg, "legend", "bottom", default=0.30))
        fig.subplots_adjust(bottom=bottom)

        parameter_y = float(_cfg_get(self.cfg, "legend", "parameter_y", default=0.20))
        estimation_y = float(_cfg_get(self.cfg, "legend", "estimation_y", default=0.09))

        fig.legend(
            handles=parameter_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, parameter_y),
            ncols=min(ncols, max(1, len(parameter_handles))),
            frameon=False,
            title=_cfg_get(self.cfg, "legend", "parameter_title", default="Parameter"),
            title_fontsize="small",
            fontsize="small",
        )
        fig.legend(
            handles=estimation_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, estimation_y),
            ncols=min(ncols, max(1, len(estimation_handles))),
            frameon=False,
            title=_cfg_get(self.cfg, "legend", "estimation_title", default="Estimation"),
            title_fontsize="small",
            fontsize="small",
        )
