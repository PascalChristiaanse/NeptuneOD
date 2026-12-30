"""Whitened-residual diagnostics for correlated (scanning) observations.

Dividing each residual component by its own marginal sigma is only correct when
the weight matrix is diagonal.  For a scanning instrument such as Gaia the
applied weight matrix carries an along-scan / across-scan correlation inside
every transit, so the marginal normalization leaves that correlation in and
inflates the variance.  The correct reduction is **whitening**::

    W = L L^T,   z = L^T r,   Cov(z) = I.

Whitening is only unique up to an orthogonal rotation, and the three plots in
this module make the choice explicit:

``WhitenedResidualScatter``
    The 2-D scatter of the two whitened components of each observation.  A
    well-calibrated solution forms a unit-variance circular cloud centred on the
    origin; the axes are the whitened components, not along/across-scan, because
    whitening mixes them.

``SymmetricWhitenedResiduals``
    The two whitened components against epoch, using the **symmetric** square
    root ``W^{1/2}`` (ZCA).  Unlike the Cholesky factor it privileges no
    component, so the correlation is spread evenly over the pair instead of being
    dumped onto the first component.

``MahalanobisResiduals``
    One point per observation: the Mahalanobis distance ``||z_i||`` of that
    observation's residual block.  This is the only reduction that is invariant
    to the choice of whitening factor, so it is the honest per-observation
    calibration diagnostic (``E[||z_i||^2] = block_size``).
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from orbitdet.analysis.statistics import rms
from orbitdet.analysis.whitening import Whitening
from orbitdet.visualization.base import (
    _make_hover_formatter,
    _set_suptitle,
    add_figure_legend,
    finalize_layout,
    legend_enabled,
    legend_ncols,
    legend_position,
)
from orbitdet.visualization.residual_base import ResidualPlot, _cfg_get
from orbitdet.visualization.residuals import (
    _configure_datetime_axis,
    _seconds_since_j2000_to_datetimes,
)

logger = logging.getLogger(__name__)

__all__ = [
    "WhitenedResidualScatter",
    "WhitenedResidualScatterComparison",
    "SymmetricWhitenedResiduals",
    "MahalanobisResiduals",
]


class _WhitenedPlotBase(ResidualPlot):
    """Shared plumbing for the whitened-residual plots.

    Resolves the clustering columns, the scan-frame rows and the per-set
    whitening, so the concrete plots only differ in what they draw.
    """

    #: Whitening factor used by this plot (``"cholesky"`` or ``"symmetric"``).
    method: str = "cholesky"

    # -- Data -----------------------------------------------------------

    @property
    def basis(self) -> str:
        """The basis the residuals and weights are read in.

        ``"scan"`` (the default) whitens the along/across-scan components, which
        is where a scanning instrument's errors are defined.  ``"canonical"``
        whitens the raw ``(RA, Dec)`` components instead, which is the only
        option for a source that records no scan angle - a flyby such as
        Voyager 2.  The whitening itself is basis-independent: it is the weight
        matrix that carries the correlation, and the basis only decides which
        components are paired with it.
        """
        basis = str(_cfg_get(self.cfg, "basis", default="scan"))
        if basis not in ("scan", "canonical"):
            raise ValueError(f"Unknown basis '{basis}'; expected 'scan' or 'canonical'.")
        return basis

    def _residual_columns(self) -> tuple[str, str]:
        """Return the two residual columns the configured basis reads."""
        if self.basis == "canonical":
            return "residual_first_rad", "residual_second_rad"
        return "residual_along_scan_rad", "residual_across_scan_rad"

    def _scan_frame(self) -> pd.DataFrame:
        """Return the rows this plot should show, filtered to the configured basis.

        Raises
        ------
        ValueError
            If the basis is ``"scan"`` and the frame carries no scan angle, so
            there is nothing to whiten.
        """
        frame = self._frame(unit=None, scan=self.basis == "scan", normalized=False)
        first_col, second_col = self._residual_columns()
        if first_col not in frame.columns or second_col not in frame.columns:
            raise ValueError(
                f"{self.__class__.__name__} needs the '{first_col}' / '{second_col}' "
                f"columns for basis '{self.basis}', but the frame does not carry them."
            )
        if self.basis == "canonical":
            return frame
        has_angle = "scan_angle" in frame.columns and frame["scan_angle"].notna().any()
        if not has_angle:
            raise ValueError(
                f"{self.__class__.__name__} requires scan angles, but the frame carries no "
                "scan_angle (the source did not record a position_angle_scan). Set "
                "basis: canonical to whiten the raw (RA, Dec) components instead."
            )
        return frame.loc[frame["scan_angle"].notna()]

    def _whitened_set(
        self, rows: pd.DataFrame, al_col: str, ac_col: str
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return ``(epochs, z)`` for one set's rows, whitened, or ``None``.

        ``z`` is the ``(n_obs, 2)`` array of whitened components: column 0 is the
        whitened first component, column 1 the whitened second.  When the set's
        weight matrix is rank-deficient the per-observation 2x2 blocks are
        whitened instead, so the pair structure survives.
        """
        if rows.empty:
            return None
        first = rows[al_col].to_numpy("float64")
        second = rows[ac_col].to_numpy("float64")
        keep = np.isfinite(first) & np.isfinite(second)
        if not keep.any():
            return None

        set_index = int(rows["observation_set_index"].iloc[0])
        weight_matrix = self.access.weight_matrix(set_index, basis=self.basis)
        n_obs = len(rows)
        if weight_matrix.shape[0] == 2 * n_obs:
            index = np.repeat(keep, 2)
            weight_matrix = weight_matrix[np.ix_(index, index)]

        residual = np.stack([first[keep], second[keep]], axis=1).ravel()
        if weight_matrix.shape[0] != residual.size:
            return None

        epochs = pd.to_numeric(rows["epoch_tdb"], errors="coerce").to_numpy("float64")[keep]
        whitening = Whitening.from_weight_matrix(weight_matrix, method=self.method)
        z = whitening.apply(residual)
        if z.size == residual.size:
            return epochs, z.reshape(-1, 2)

        # Rank-deficient: whiten each observation's own 2x2 block.
        out = np.full((residual.size // 2, 2), np.nan)
        for i in range(residual.size // 2):
            block = weight_matrix[2 * i : 2 * i + 2, 2 * i : 2 * i + 2]
            block_whitening = Whitening.from_weight_matrix(block, method=self.method)
            z_pair = block_whitening.apply(residual[2 * i : 2 * i + 2])
            out[i, : z_pair.size] = z_pair
        return epochs, out

    def _grouped_whitened(self, frame: pd.DataFrame, group_cols: list[str]):
        """Yield ``(label, epochs, z)`` per cluster, with ``z`` an ``(n, 2)`` array."""
        al_col, ac_col = self._residual_columns()
        for key, cluster in frame.groupby(group_cols, dropna=False, sort=True):
            label = self._group_label(key, group_cols)
            set_column = (
                cluster["observation_set_index"].astype(int)
                if "observation_set_index" in cluster.columns
                else None
            )
            set_indices = (
                cluster["observation_set_index"].dropna().astype(int).unique().tolist()
                if set_column is not None
                else []
            )
            epoch_chunks: list[np.ndarray] = []
            z_chunks: list[np.ndarray] = []
            for set_index in set_indices:
                rows = cluster if set_column is None else cluster.loc[set_column == set_index]
                whitened = self._whitened_set(rows, al_col, ac_col)
                if whitened is None:
                    continue
                epochs, z = whitened
                epoch_chunks.append(epochs)
                z_chunks.append(z)
            if not epoch_chunks:
                continue
            yield label, np.concatenate(epoch_chunks), np.vstack(z_chunks)


class WhitenedResidualScatter(_WhitenedPlotBase):
    """Joint plot of the two whitened residual components per observation.

    Each observation contributes one point ``(z_1, z_2)``.  A well-calibrated
    solution forms a unit-variance circular cloud centred on the origin, so the
    reference circles at 1, 2 and 3 sigma make miscalibration immediately
    visible.  The axes are the *whitened* components, not along/across-scan:
    whitening mixes the two, so labelling them AL/AC would be wrong.

    The joint axes carry the scatter and the two marginal axes carry the
    distribution of each component, so the spread along either axis is read
    directly rather than inferred from the cloud.  A correctly weighted set has
    both marginals centred on zero with unit width.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block (``conf/figures/<name>.yaml``).
        ``group_by``, ``include_rejected`` and the ``styling`` keys are read here.
    access : ObservationAccess
        The access layer whose derived frame is plotted.
    """

    def _make_figure(self):
        plot_cfg = self.cfg
        fig_w, fig_h = self._figure_size()

        frame = self._scan_frame()
        group_cols = self._grouping()
        self._require_columns(frame, group_cols)

        colors, marker_size, marker_types = self._styling()
        alpha = float(_cfg_get(plot_cfg, "styling", "alpha", default=0.5))
        n_bins = int(_cfg_get(plot_cfg, "styling", "n_bins", default=40))
        hist_element = str(_cfg_get(plot_cfg, "styling", "hist_element", default="step"))
        hist_alpha = float(_cfg_get(plot_cfg, "styling", "hist_alpha", default=0.5))

        # One row per observation, so the marginals can bin the same values the
        # joint scatters.  ``_grouped_whitened`` yields the whitened pairs per
        # cluster; the label is carried alongside so the marginals can colour by
        # the same series the scatter does.
        series = []
        for index, (label, _epochs, z) in enumerate(self._grouped_whitened(frame, group_cols)):
            radius = rms(z.ravel())
            series.append(
                {
                    "label": f"{label} - RMS(z): {radius:.3f}" if np.isfinite(radius) else label,
                    "color": colors(index % colors.N),
                    "marker": marker_types[index % len(marker_types)],
                    "z1": z[:, 0],
                    "z2": z[:, 1],
                }
            )

        # ``JointGrid`` lays itself out with ``tight_layout``, which the journal
        # style's constrained-layout rcParam would override (and warn about), so
        # the grid is built with that rcParam disabled for this figure only.
        with plt.rc_context({"figure.constrained_layout.use": False}):
            grid = sns.JointGrid(height=fig_h, ratio=3, space=0.25, marginal_ticks=False)
        grid.figure.set_size_inches(fig_w, fig_h)

        for entry in series:
            grid.ax_joint.scatter(
                entry["z1"],
                entry["z2"],
                marker=entry["marker"],
                s=marker_size,
                color=entry["color"],
                alpha=alpha,
                label=entry["label"],
            )

        # Reference circles at 1, 2 and 3 sigma.
        theta = np.linspace(0.0, 2.0 * np.pi, 256)
        for radius in (1.0, 2.0, 3.0):
            grid.ax_joint.plot(
                radius * np.cos(theta),
                radius * np.sin(theta),
                color="grey",
                linestyle="--",
                linewidth=0.8,
                zorder=0,
            )
        grid.ax_joint.axhline(0.0, color="black", linewidth=0.8, zorder=0)
        grid.ax_joint.axvline(0.0, color="black", linewidth=0.8, zorder=0)
        grid.ax_joint.set_aspect("equal", adjustable="box")

        # The marginals bin the same values the joint scatters, one outline per
        # series.  ``stat="density"`` keeps the height comparable between series
        # of different sizes, and ``common_norm=False`` stops a large series from
        # flattening a small one.
        for entry in series:
            sns.histplot(
                x=entry["z1"],
                ax=grid.ax_marg_x,
                bins=n_bins,
                stat="density",
                element=hist_element,
                fill=False,
                color=entry["color"],
                alpha=hist_alpha,
                linewidth=1.2,
                legend=False,
            )
            sns.histplot(
                y=entry["z2"],
                ax=grid.ax_marg_y,
                bins=n_bins,
                stat="density",
                element=hist_element,
                fill=False,
                color=entry["color"],
                alpha=hist_alpha,
                linewidth=1.2,
                legend=False,
            )

        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Whitened component 1 [$\\sigma$]")
        y_label = _cfg_get(plot_cfg, "axes", "y_label", default="Whitened component 2 [$\\sigma$]")
        grid.ax_joint.set_xlabel(x_label)
        grid.ax_joint.set_ylabel(y_label)
        _set_suptitle(grid.figure, self._suptitle(frame, "suptitle", ""))

        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default="z1")
        hover_y_label = _cfg_get(plot_cfg, "axes", "hover_y_label", default="z2")
        grid.ax_joint.format_coord = _make_hover_formatter(
            hover_x_label, hover_y_label, datetime_x=False
        )

        _joint_legend(grid, plot_cfg)
        finalize_layout(grid.figure, rect=(0.0, 0.02, 1.0, 0.96))
        return grid.figure, grid.ax_joint


def _joint_legend(grid, plot_cfg) -> None:
    """Draw a joint plot's legend, honouring ``legend.position``.

    ``JointGrid`` installs a placeholder layout engine, so the legend is drawn on
    the joint axes for the ``panel`` placement and as a figure legend for
    ``bottom``; :func:`finalize_layout` then reserves the band.
    """
    if not legend_enabled(plot_cfg):
        return
    handles, labels = grid.ax_joint.get_legend_handles_labels()
    if not handles:
        return
    if legend_position(plot_cfg, default="bottom") == "panel":
        grid.ax_joint.legend(
            handles,
            labels,
            ncols=legend_ncols(plot_cfg),
            loc=str(_cfg_get(plot_cfg, "legend", "loc", default="upper right")),
            frameon=False,
        )
        return
    add_figure_legend(grid.figure, handles, labels, plot_cfg, extra_kwargs={"frameon": False})


class WhitenedResidualScatterComparison(_WhitenedPlotBase):
    """Overlay the whitened residual clouds of several weighting schemes.

    The per-scheme figure answers "how does this scheme's calibration look?"; this
    one answers "do the schemes disagree?", which is the question the sensitivity
    study asks.  Each scheme is one series, labelled by its entry in ``labels``.

    The cloud is the *correlation structure* the one-dimensional Mahalanobis
    distance hides: a scheme that assigns correlated weights produces an elongated
    cloud along the whitened axes, while a scheme that assigns independent sigmas
    produces a circular one.  Both are unit-variance when the weights are right,
    so the shape is the extra information.

    The whitened components are not comparable across schemes in absolute
    orientation - whitening is unique only up to an orthogonal rotation, and each
    scheme's weight matrix factors differently - so the figure compares the
    *spread and shape* of the clouds, not their orientation.  The reference
    circles at 1, 2 and 3 sigma mark the unit-variance target.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block.  ``labels``, ``select``,
        ``include_rejected`` and the ``styling`` keys are read here.
    accesses : sequence of ObservationAccess
        The access layers to overlay, in plotting order.
    labels : sequence of str, optional
        Legend labels, one per access layer.  Defaults to ``Scheme 0``, ...
    """

    def __init__(self, cfg, accesses, labels=None):
        if not accesses:
            raise ValueError("accesses must be a non-empty sequence of ObservationAccess.")
        # The base class wants a single access layer; the first one supplies the
        # output name and the figure size.
        super().__init__(cfg, accesses[0])
        self.accesses = list(accesses)
        self.labels = (
            list(labels)
            if labels is not None
            else [f"Scheme {index}" for index in range(len(self.accesses))]
        )
        if len(self.labels) != len(self.accesses):
            raise ValueError(
                f"labels has {len(self.labels)} entries but "
                f"{len(self.accesses)} access layer(s) were given."
            )

    def _make_figure(self):
        plot_cfg = self.cfg
        fig_w, fig_h = self._figure_size()

        colors, marker_size, marker_types = self._styling()
        alpha = float(_cfg_get(plot_cfg, "styling", "alpha", default=0.35))
        n_bins = int(_cfg_get(plot_cfg, "styling", "n_bins", default=40))
        hist_element = str(_cfg_get(plot_cfg, "styling", "hist_element", default="step"))
        hist_alpha = float(_cfg_get(plot_cfg, "styling", "hist_alpha", default=0.5))

        series = []
        for index, (access, label) in enumerate(zip(self.accesses, self.labels)):
            # The base class reads ``self.access``; point it at this scheme's layer
            # so the shared whitening plumbing resolves the right weight matrix.
            self.access = access
            frame = self._scan_frame()
            if frame.empty:
                continue
            z_chunks: list[np.ndarray] = []
            for _, _epochs, z in self._grouped_whitened(frame, ["observation_set_index"]):
                z_chunks.append(z)
            if not z_chunks:
                continue
            z = np.vstack(z_chunks)
            radius = rms(z.ravel())
            series.append(
                {
                    "label": f"{label} - RMS(z): {radius:.3f}" if np.isfinite(radius) else label,
                    "color": colors(index % colors.N),
                    "marker": marker_types[index % len(marker_types)],
                    "z1": z[:, 0],
                    "z2": z[:, 1],
                }
            )

        # ``JointGrid`` lays itself out with ``tight_layout``, which the journal
        # style's constrained-layout rcParam would override (and warn about), so
        # the grid is built with that rcParam disabled for this figure only.
        with plt.rc_context({"figure.constrained_layout.use": False}):
            grid = sns.JointGrid(height=fig_h, ratio=3, space=0.25, marginal_ticks=False)
        grid.figure.set_size_inches(fig_w, fig_h)

        for entry in series:
            grid.ax_joint.scatter(
                entry["z1"],
                entry["z2"],
                marker=entry["marker"],
                s=marker_size,
                color=entry["color"],
                alpha=alpha,
                label=entry["label"],
            )

        # Reference circles at 1, 2 and 3 sigma.
        theta = np.linspace(0.0, 2.0 * np.pi, 256)
        for radius in (1.0, 2.0, 3.0):
            grid.ax_joint.plot(
                radius * np.cos(theta),
                radius * np.sin(theta),
                color="grey",
                linestyle="--",
                linewidth=0.8,
                zorder=0,
            )
        grid.ax_joint.axhline(0.0, color="black", linewidth=0.8, zorder=0)
        grid.ax_joint.axvline(0.0, color="black", linewidth=0.8, zorder=0)
        grid.ax_joint.set_aspect("equal", adjustable="box")

        # The marginals bin the same values the joint scatters, one outline per
        # scheme.  ``stat="density"`` keeps the height comparable between schemes
        # of different sizes, and the outlines rather than filled bars keep seven
        # overlapping series readable.
        for entry in series:
            sns.histplot(
                x=entry["z1"],
                ax=grid.ax_marg_x,
                bins=n_bins,
                stat="density",
                element=hist_element,
                fill=False,
                color=entry["color"],
                alpha=hist_alpha,
                linewidth=1.2,
                legend=False,
            )
            sns.histplot(
                y=entry["z2"],
                ax=grid.ax_marg_y,
                bins=n_bins,
                stat="density",
                element=hist_element,
                fill=False,
                color=entry["color"],
                alpha=hist_alpha,
                linewidth=1.2,
                legend=False,
            )

        grid.ax_joint.set_xlabel(
            _cfg_get(plot_cfg, "axes", "x_label", default="Whitened component 1 [$\\sigma$]")
        )
        grid.ax_joint.set_ylabel(
            _cfg_get(plot_cfg, "axes", "y_label", default="Whitened component 2 [$\\sigma$]")
        )
        grid.ax_joint.format_coord = _make_hover_formatter(
            _cfg_get(plot_cfg, "axes", "hover_x_label", default="z1"),
            _cfg_get(plot_cfg, "axes", "hover_y_label", default="z2"),
            datetime_x=False,
        )
        _set_suptitle(grid.figure, self._suptitle(self._scan_frame(), "suptitle", ""))

        _joint_legend(grid, plot_cfg)
        finalize_layout(grid.figure, rect=(0.0, 0.02, 1.0, 0.96))
        return grid.figure, grid.ax_joint


class SymmetricWhitenedResiduals(_WhitenedPlotBase):
    """Whitened residual components against epoch, using symmetric whitening.

    Identical in layout to :class:`~orbitdet.visualization.residuals.NormalizedResidualScan`
    but whitened through the symmetric square root ``W^{1/2}`` (ZCA) instead of
    the Cholesky factor.  The Cholesky factor is lower-triangular, so it dumps the
    whole intra-block correlation onto the first component; the symmetric root
    spreads it evenly, which makes the two panels comparable.

    The panels are still *mixtures* of along- and across-scan, so they are
    labelled generically.  Use :class:`MahalanobisResiduals` for a reduction that
    does not depend on the whitening factor at all.
    """

    def __init__(self, *args, **kwargs):
        # This plot is defined by its whitening method; ignore any other choice.
        super().__init__(*args, **kwargs)

    method = "symmetric"

    def _make_figure(self):
        plot_cfg = self.cfg
        fig_w, fig_h = self._figure_size()
        fig, axs = plt.subplots(2, 1, figsize=(fig_w, fig_h), sharex=True)

        frame = self._scan_frame()
        group_cols = self._grouping()
        self._require_columns(frame, group_cols)

        colors, marker_size, marker_types = self._styling()

        for index, (label, epochs, z) in enumerate(self._grouped_whitened(frame, group_cols)):
            color = colors(index % colors.N)
            marker = marker_types[index % len(marker_types)]
            datetimes = _seconds_since_j2000_to_datetimes(epochs)
            for component, ax in enumerate(axs):
                values = z[:, component]
                radius = rms(values)
                ax.scatter(
                    datetimes,
                    values,
                    marker=marker,
                    s=marker_size,
                    color=color,
                    alpha=0.5,
                    label=f"{label} - RMS(z): {radius:.3f}" if np.isfinite(radius) else label,
                )

        for ax in axs:
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.axhline(1.0, color="grey", linestyle="--", linewidth=0.8)
            ax.axhline(-1.0, color="grey", linestyle="--", linewidth=0.8)

        title_first = _cfg_get(plot_cfg, "titles", "first", default="Whitened component 1")
        title_second = _cfg_get(plot_cfg, "titles", "second", default="Whitened component 2")
        axs[0].set_title(title_first)
        axs[1].set_title(title_second)

        y_label = _cfg_get(plot_cfg, "axes", "y_label", default="Whitened residual [$\\sigma$]")
        axs[0].set_ylabel(y_label)
        axs[1].set_ylabel(y_label)
        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        axs[0].set_xlabel(x_label)
        axs[1].set_xlabel(x_label)
        _configure_datetime_axis(axs[0])
        _configure_datetime_axis(axs[1])

        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default="Epoch")
        hover_y_label = _cfg_get(
            plot_cfg, "axes", "hover_y_label", default="Whitened residual [$\\sigma$]"
        )
        fmt = _make_hover_formatter(hover_x_label, hover_y_label)
        axs[0].format_coord = fmt
        axs[1].format_coord = fmt

        self._legend(axs[0])
        self._legend(axs[1])
        _set_suptitle(fig, self._suptitle(frame, "suptitle", ""))
        finalize_layout(fig)
        return fig, axs


class MahalanobisResiduals(_WhitenedPlotBase):
    """Per-observation Mahalanobis distance against epoch.

    Each observation contributes a single point: the Mahalanobis distance of its
    residual block, ``||z_i|| = sqrt(r_i^T W_i r_i)``.  This is the only
    reduction that is invariant to the choice of whitening factor (Cholesky and
    symmetric whitening give the same value), so it is the honest
    per-observation calibration diagnostic.

    For a 2-component block the squared distance is chi-squared with 2 degrees of
    freedom, so ``E[||z_i||^2] = 2`` and the reference line sits at
    ``sqrt(2) ~ 1.414``.  A well-calibrated solution scatters around it.
    """

    def _make_figure(self):
        plot_cfg = self.cfg
        fig_w, fig_h = self._figure_size()
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        frame = self._scan_frame()
        group_cols = self._grouping()
        self._require_columns(frame, group_cols)

        colors, marker_size, marker_types = self._styling()

        for index, (label, epochs, z) in enumerate(self._grouped_whitened(frame, group_cols)):
            color = colors(index % colors.N)
            marker = marker_types[index % len(marker_types)]
            distance = np.sqrt(np.nansum(z**2, axis=1))
            mean_distance = float(np.nanmean(distance)) if distance.size else np.nan
            ax.scatter(
                _seconds_since_j2000_to_datetimes(epochs),
                distance,
                marker=marker,
                s=marker_size,
                color=color,
                alpha=0.5,
                label=(
                    f"{label} - mean d: {mean_distance:.3f}"
                    if np.isfinite(mean_distance)
                    else label
                ),
            )

        # E[d^2] = block_size = 2, so the reference line is sqrt(2).
        expected = np.sqrt(2.0)
        ax.axhline(expected, color="black", linewidth=0.8, label=f"E[d] = sqrt(2) = {expected:.3f}")
        ax.axhline(2.0 * expected, color="grey", linestyle="--", linewidth=0.8)

        y_label = _cfg_get(plot_cfg, "axes", "y_label", default="Mahalanobis distance [$\\sigma$]")
        ax.set_ylabel(y_label)
        x_label = _cfg_get(plot_cfg, "axes", "x_label", default="Epoch")
        ax.set_xlabel(x_label)
        _configure_datetime_axis(ax)

        hover_x_label = _cfg_get(plot_cfg, "axes", "hover_x_label", default="Epoch")
        hover_y_label = _cfg_get(plot_cfg, "axes", "hover_y_label", default="Mahalanobis distance")
        ax.format_coord = _make_hover_formatter(hover_x_label, hover_y_label)

        ax.set_title(self._suptitle(frame, "suptitle", ""))
        self._legend(ax)
        finalize_layout(fig)
        return fig, ax


class MahalanobisResidualsComparison(_WhitenedPlotBase):
    """Overlay the Mahalanobis distances of several weighting schemes.

    The per-scheme figure answers "how does this scheme's calibration look?"; this
    one answers "do the schemes disagree?", which is the question the sensitivity
    study asks.  Each scheme is one series, labelled by its entry in ``labels``.

    The distance is invariant to the whitening factor, so the comparison is
    between the *weight matrices* the schemes applied and nothing else - which is
    exactly the quantity under test.  A scheme that inflates its sigmas produces a
    visibly lower band; a scheme that assigns correlated weights produces a band
    whose scatter the marginal normalization would have hidden.

    Parameters
    ----------
    cfg : DictConfig
        The figure's own configuration block.  ``labels``, ``select`` and
        ``include_rejected`` are read here.
    accesses : sequence of ObservationAccess
        The access layers to overlay, in plotting order.
    labels : sequence of str, optional
        Legend labels, one per access layer.  Defaults to ``Scheme 0``, ...
    """

    def __init__(self, cfg, accesses, labels=None):
        if not accesses:
            raise ValueError("accesses must be a non-empty sequence of ObservationAccess.")
        # The base class wants a single access layer; the first one supplies the
        # output name and the figure size.
        super().__init__(cfg, accesses[0])
        self.accesses = list(accesses)
        self.labels = list(labels) if labels is not None else [
            f"Scheme {index}" for index in range(len(self.accesses))
        ]
        if len(self.labels) != len(self.accesses):
            raise ValueError(
                f"labels has {len(self.labels)} entries but "
                f"{len(self.accesses)} access layer(s) were given."
            )

    def _make_figure(self):
        plot_cfg = self.cfg
        fig_w, fig_h = self._figure_size()
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        colors, marker_size, marker_types = self._styling()
        alpha = float(_cfg_get(plot_cfg, "styling", "alpha", default=0.35))

        for index, (access, label) in enumerate(zip(self.accesses, self.labels)):
            # The base class reads ``self.access``; point it at this scheme's layer
            # so the shared whitening plumbing resolves the right weight matrix.
            self.access = access
            frame = self._scan_frame()
            if frame.empty:
                continue
            distance_chunks: list[np.ndarray] = []
            epoch_chunks: list[np.ndarray] = []
            for _, epochs, z in self._grouped_whitened(frame, ["observation_set_index"]):
                distance_chunks.append(np.sqrt(np.nansum(z**2, axis=1)))
                epoch_chunks.append(epochs)
            if not distance_chunks:
                continue
            distance = np.concatenate(distance_chunks)
            epochs = np.concatenate(epoch_chunks)
            mean_distance = float(np.nanmean(distance)) if distance.size else np.nan
            ax.scatter(
                _seconds_since_j2000_to_datetimes(epochs),
                distance,
                marker=marker_types[index % len(marker_types)],
                s=marker_size,
                color=colors(index % colors.N),
                alpha=alpha,
                label=(
                    f"{label} - mean d: {mean_distance:.3f}"
                    if np.isfinite(mean_distance)
                    else label
                ),
            )

        expected = np.sqrt(2.0)
        ax.axhline(expected, color="black", linewidth=0.8, label=f"E[d] = sqrt(2) = {expected:.3f}")
        ax.axhline(2.0 * expected, color="grey", linestyle="--", linewidth=0.8)

        ax.set_ylabel(
            _cfg_get(plot_cfg, "axes", "y_label", default="Mahalanobis distance [$\\sigma$]")
        )
        ax.set_xlabel(_cfg_get(plot_cfg, "axes", "x_label", default="Epoch"))
        _configure_datetime_axis(ax)

        ax.format_coord = _make_hover_formatter(
            _cfg_get(plot_cfg, "axes", "hover_x_label", default="Epoch"),
            _cfg_get(plot_cfg, "axes", "hover_y_label", default="Mahalanobis distance"),
        )
        ax.set_title(self._suptitle(self._scan_frame(), "suptitle", ""))
        self._legend(ax)
        finalize_layout(fig)
        return fig, ax
