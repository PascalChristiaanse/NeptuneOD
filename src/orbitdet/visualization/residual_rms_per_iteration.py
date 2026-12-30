import matplotlib.pyplot as plt
import numpy as np

from orbitdet.visualization.estimation_base import EstimationPlot, _cfg_get


class ResidualRMSPerIteration(EstimationPlot):
    """Plot the RMS of the residuals per iteration of the estimation process.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
    estimation_output : est_an.EstimationOutput
        The estimation output whose ``residual_history`` is plotted.
    """

    @property
    def y_scale(self) -> str:
        """The y-axis scale, from ``axes.y_scale``.

        ``"linear"`` is the default.  ``"log"`` is what the convergence of a fit
        is read on: the RMS drops by orders of magnitude, and a linear axis
        flattens every iteration after the first few onto the baseline.
        """
        scale = str(_cfg_get(self.cfg, "axes", "y_scale", default="linear"))
        if scale not in ("linear", "log"):
            raise ValueError(f"Unknown y_scale '{scale}'; expected 'linear' or 'log'.")
        return scale

    def _make_figure(self):
        estimation_output = self.estimation_output

        rms_per_iteration = []
        for iteration in range(estimation_output.residual_history.shape[1]):
            residuals = estimation_output.residual_history[:, iteration]
            rms = np.sqrt(np.mean(residuals**2))
            rms_per_iteration.append(rms)

        scale = self.y_scale
        if scale == "log" and not all(value > 0.0 for value in rms_per_iteration):
            raise ValueError(
                "axes.y_scale 'log' requires a strictly positive RMS at every iteration."
            )

        fig, ax = plt.subplots()
        ax.plot(rms_per_iteration, marker="o")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("RMS of Residuals")
        ax.set_title(_cfg_get(self.cfg, "titles", "suptitle", default=""))
        if scale != "linear":
            ax.set_yscale(scale)
        ax.grid(which="both")
        return fig, ax
