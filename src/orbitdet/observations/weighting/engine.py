"""Engine that orchestrates weighting over an ObservationCollection.

The :class:`WeightEngine` applies a :class:`WeightStrategy` to every
observation set in a collection, optionally partitioned by clustering levels,
and assigns the resulting weights via ``set_tabulated_weights``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import tudatpy.dynamics.environment as env
import tudatpy.estimation.observations as obs
from omegaconf import DictConfig, OmegaConf

from ..clustering import build_cluster_list
from ..plan import compile_plan
from ..utils import get_set_identifier
from .base import WeightStrategy
from .builder import build_strategy

logger = logging.getLogger(__name__)


def _view_value(view, column: str, default):
    """Return one standard-frame column for a set, or *default* without a view.

    The weights report is descriptive, so a missing view or a column the source
    did not populate degrades to the set identifier rather than raising.
    """
    if view is None:
        return default
    try:
        values = view.column(column)
    except KeyError:
        return default
    if len(values) == 0:
        return default
    return values[0]


def _rescale_report(weights_df: pd.DataFrame, sigma_scale: float) -> pd.DataFrame:
    """Return the weights report with its weight columns divided by ``sigma_scale**2``.

    The report is what the figures and the table read the applied weights from, so
    a global calibration factor has to be reflected in it or the report would
    describe a weighting the fit did not use.
    """
    scaled = weights_df.copy()
    for column in ("weight_ra", "weight_dec"):
        if column in scaled.columns:
            scaled[column] = scaled[column] / sigma_scale**2
    return scaled


def _coordinate_type_label(coordinate_kind: str) -> tuple[str, str]:
    """Map a ``coordinate_kind`` value to human-readable RA/DEC axis labels.

    These are presentation strings for the weight summary tables, so they live
    here rather than in the frame schema: ``coordinate_kind`` already carries the
    semantic content, and the LaTeX markup is a plotting concern.

    Parameters
    ----------
    coordinate_kind : str
        The standard frame's ``coordinate_kind`` value (``"ra_dec"``,
        ``"position_angle_separation"``, ``"cartesian_xy"``, ...).

    Returns
    -------
    tuple[str, str]
        ``(first_label, second_label)``, empty strings when the kind is unknown.
    """
    kind = str(coordinate_kind).lower()
    if "position_angle" in kind:
        return (r"$\rho$", r"$\theta$")
    if "cartesian" in kind:
        return ("$x$", "$y$")
    if "ra_dec" in kind:
        return (r"$\alpha$", r"$\delta$")
    return ("", "")


class WeightEngine:
    """Orchestrates weighting over an ObservationCollection.

    Parameters
    ----------
    strategy : WeightStrategy
        The weighting strategy to apply.  Ignored when *plan* is given.
    clustering : DictConfig | None
        Clustering configuration (defines levels like sections, timeframes).
        If None, each set is treated as a single cluster.
    min_sigma_arcsec : float
        Floor on sigma in arcseconds.
    plan : Plan | None
        A default-plus-overrides plan.  When given, each set is routed to the
        first entry whose selection matches its rows, and that entry supplies
        both the strategy and the clustering.  *strategy* and *clustering* are
        then unused.
    """

    def __init__(
        self,
        strategy: WeightStrategy | None = None,
        clustering: DictConfig | None = None,
        min_sigma_arcsec: float = 0.01,
        plan=None,
        sigma_scale: float = 1.0,
        sigma_scale_select: str | None = None,
    ):
        if plan is None and strategy is None:
            raise ValueError("WeightEngine needs either a strategy or a plan.")
        if not np.isfinite(sigma_scale) or sigma_scale <= 0.0:
            raise ValueError(
                f"'sigma_scale' must be a positive finite number, got {sigma_scale!r}."
            )
        self._strategy = strategy
        self._clustering = clustering
        self._min_sigma_arcsec = min_sigma_arcsec
        self._plan = plan
        # Multiplies every sigma the plan resolves, so a calibration factor can be
        # applied to the whole weighting without touching each strategy's config.
        # ``sigma_scale_select`` scopes it to the sets whose frame rows match, so a
        # factor derived from one dataset's chi-squared does not rescale the others.
        self._sigma_scale = float(sigma_scale)
        self._sigma_scale_select = sigma_scale_select
        # Strategies built from plan entries, keyed by entry label.
        self._plan_strategies: dict[str, WeightStrategy] = {}

    @property
    def strategy(self) -> WeightStrategy | None:
        """The single weighting strategy, or ``None`` when driven by a plan."""
        return self._strategy

    @property
    def plan(self):
        """The default-plus-overrides plan, or ``None`` for a single strategy."""
        return self._plan

    def _scale_applies(self, view) -> bool:
        """Whether the global sigma scale applies to the set behind ``view``.

        Without a ``sigma_scale_select`` it applies to every set.  With one, it
        applies only when the set's frame rows match the query - which is what
        keeps a factor derived from one dataset's chi-squared from rescaling the
        others.
        """
        if self._sigma_scale_select is None:
            return True
        if view is None:
            return False
        return bool(view.frame.query(self._sigma_scale_select).shape[0])

    def _strategy_for_entry(self, entry) -> WeightStrategy:
        """Build (once) and return the strategy a plan entry names."""
        if entry.label not in self._plan_strategies:
            self._plan_strategies[entry.label] = build_strategy(
                entry.strategy, clustering=entry.clustering
            )
        return self._plan_strategies[entry.label]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def apply(
        self,
        collection: obs.ObservationCollection,
        bodies: env.SystemOfBodies,
        output_dir: str | Path | None = None,
        access=None,
    ) -> tuple[obs.ObservationCollection, pd.DataFrame]:
        """Compute and assign weights to all observation sets.

        Parameters
        ----------
        collection : ObservationCollection
            The observation collection to weight.  Residuals must be populated.
        bodies : SystemOfBodies
            The system of bodies (passed through to strategies).
        output_dir : str | Path, optional
            If provided, the per-observation weights DataFrame is saved to
            ``<output_dir>/observation_weights.csv``.
        access : ObservationAccess, optional
            The access layer for this collection.  When provided, each set is
            wrapped in a :class:`~orbitdet.analysis.set_view.SetView` so
            strategies can read standard-frame columns (notably ``scan_angle``)
            and the weights report can carry the set's provenance
            (``source_set_id``, ``observatory_code``, ...).  When omitted, the
            strategies run without a view and must use their frame-free paths,
            and the report falls back to the set identifier.

            The layer is rebound to ``collection`` when it was built from a
            different one, which is the normal case after outlier rejection: the
            caller builds it before the rejected rows are dropped, and a view
            indexes into the collection it was built from.  Without the rebind a
            strategy would read the wrong set's rows, or a column longer than the
            set and so silently unusable.

        Returns
        -------
        tuple[ObservationCollection, pd.DataFrame]
            - The weighted ``ObservationCollection`` (modified in place).
            - A DataFrame with per-observation weight metadata.
        """
        all_sets = collection.get_single_observation_sets()
        if self._plan is not None:
            logger.info(
                "WeightEngine: applying a plan with %d override(s) to %d observation set(s)",
                len(self._plan.overrides),
                len(all_sets),
            )
        else:
            logger.info(
                "WeightEngine: applying '%s' strategy to %d observation set(s)",
                self._strategy.__class__.__name__,
                len(all_sets),
            )

        # A ``SetView`` indexes into ``access.collection``, so it only describes
        # the set at that position when the two collections are the same one.
        # Outlier rejection replaces the collection, and the access layer built
        # before it still holds the pre-rejection sets: the view would then hand
        # a strategy the wrong set's rows, or a column longer than the set and so
        # silently unusable.  Rebinding is what the callers do after weighting
        # anyway; doing it here means no caller can forget.
        if access is not None and getattr(access, "collection", collection) is not collection:
            logger.debug(
                "WeightEngine: rebinding the access layer to the collection being weighted."
            )
            access.collection = collection
            access.refresh()

        all_dfs: list[pd.DataFrame] = []

        for set_index, obs_set in enumerate(all_sets):
            set_id = get_set_identifier(obs_set)
            times = np.array([t.to_float() for t in obs_set.observation_times])
            n_obs = len(times)

            if n_obs == 0:
                logger.debug("WeightEngine: skipping empty set '%s'", set_id)
                continue

            # The set's window onto the access layer, so strategies can read
            # standard-frame columns (scan_angle, observatory_code, ...).
            view = None
            if access is not None:
                # Imported here: ``orbitdet.analysis`` imports this package.
                from ...analysis.set_view import SetView

                view = SetView.build(access, set_index)

            # Resolve the strategy and clustering for this set.  A plan routes
            # on the set's own frame rows, so the match can use any column, not
            # just the set identifier.
            if self._plan is not None:
                entry = self._plan.entry_for(view.frame if view is not None else None)
                strategy = self._strategy_for_entry(entry)
                clustering = entry.clustering
                logger.debug("WeightEngine [%s]: plan entry %s", set_id, entry.label)
            else:
                strategy = self._strategy
                clustering = self._clustering

            # Build clusters from the clustering config
            clusters = build_cluster_list(times, set_id, clustering, view=view)
            logger.debug(
                "WeightEngine [%s]: %d clusters across levels: %s",
                set_id,
                len(clusters),
                {g.level for g in clusters},
            )

            # Compute weights
            weights_array, weights_df = strategy.compute_weights(
                obs_set,
                clusters,
                set_id,
                self._min_sigma_arcsec,
                view=view,
            )

            # Strategies whose weights are not diagonal in (RA, Dec) (e.g. fixed
            # along/across-scan weights) return per-observation 2x2 blocks.
            block_weights = None
            compute_blocks = getattr(strategy, "compute_block_weights", None)
            if callable(compute_blocks):
                block_weights = compute_blocks(
                    obs_set,
                    clusters,
                    set_id,
                    self._min_sigma_arcsec,
                    view=view,
                )

            if len(weights_array) == 0:
                logger.warning("WeightEngine: no weights computed for set '%s'", set_id)
                continue

            # A global calibration factor multiplies every sigma, so every weight
            # scales by 1/s^2.  It is applied here rather than inside each
            # strategy so one factor covers the whole plan, including the
            # strategies that build their own full transit matrix.
            if self._sigma_scale != 1.0 and self._scale_applies(view):
                weights_array = weights_array / self._sigma_scale**2
                if block_weights is not None:
                    block_weights = [block / self._sigma_scale**2 for block in block_weights]
                weights_df = _rescale_report(weights_df, self._sigma_scale)

            # Whether this strategy's weights *are* the full archive matrix (e.g.
            # the Gaia transit covariance), in which case the engine must leave
            # the matrix alone rather than stacking tabulated weights on top.
            preserve = getattr(strategy, "preserve_full_weight_matrix", False)

            if getattr(obs_set, "has_full_weight_matrix_contribution", False) and preserve:
                # The set carries a full (off-diagonal) archive weight matrix (e.g. the Gaia
                # transit covariance).  Tudat adds the tabulated base weights on top of the full
                # matrix, so applying the strategy weights here would double-count them.  Leave
                # the full matrix untouched and only record the strategy weights for reporting.
                if self._sigma_scale != 1.0 and self._scale_applies(view):
                    obs_set.set_full_weight_matrix(
                        np.asarray(obs_set.full_weight_matrix, dtype=float) / self._sigma_scale**2
                    )
                logger.info(
                    "WeightEngine [%s]: full archive weight matrix present; leaving weights "
                    "untouched (strategy '%s' recorded for reporting only).",
                    set_id,
                    strategy.__class__.__name__,
                )
            else:
                # Clear any pre-existing full weight-matrix contribution so it does not stack
                # additively on top of the base weights we are about to assign.
                if getattr(obs_set, "has_full_weight_matrix_contribution", False):
                    try:
                        obs_set.set_full_weight_matrix(np.zeros((0, 0)))
                    except Exception as exc:
                        logger.warning(
                            "WeightEngine [%s]: could not clear full weight matrix: %s",
                            set_id,
                            exc,
                        )

                # Assign weights via Tudat's set_tabulated_weights
                try:
                    if block_weights is not None:
                        # Non-diagonal (in RA/Dec) weights: one 2x2 block per observation.
                        obs_set.set_block_diagonal_weights(block_weights)
                    else:
                        obs_set.set_tabulated_weights(weights_array)
                except Exception as exc:
                    logger.error(
                        "WeightEngine: failed to set weights for set '%s': %s", set_id, exc
                    )
                    raise

            # Enrich the report with the set's provenance, read from the standard
            # frame through the view.  Reading by set index (rather than popping a
            # queue keyed by set_id) keeps the attribution correct when several
            # datasets observed from the same station: the merge reorders sets, so
            # a queue would hand a set another dataset's metadata.
            weights_df["source_name"] = _view_value(view, "reference", set_id)
            weights_df["dataset_id"] = _view_value(view, "source_set_id", set_id)
            weights_df["observatory_code"] = _view_value(view, "observatory_code", set_id)
            ra_type, dec_type = _coordinate_type_label(_view_value(view, "coordinate_kind", ""))
            weights_df["ra_type"] = ra_type
            weights_df["dec_type"] = dec_type

            all_dfs.append(weights_df)

        if all_dfs:
            combined_df = pd.concat(all_dfs, ignore_index=True)
            logger.info(
                "WeightEngine: assigned weights to %d observations",
                len(combined_df),
            )

            # Save to CSV if output_dir is provided
            if output_dir is not None:
                output_path = Path(output_dir) / "observation_weights.csv"
                combined_df.to_csv(output_path, index=False)
                logger.info("WeightEngine: weights saved to %s", output_path)
        else:
            combined_df = pd.DataFrame()

        return collection, combined_df

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls, cfg: DictConfig, default_clustering: DictConfig | None = None
    ) -> WeightEngine:
        """Build an engine from a Hydra configuration node.

        The config is a plan: a ``default`` entry plus optional ``overrides``::

            weighting:
              min_sigma_arcsec: 0.005
              clustering:                 # plan-wide default
                levels: [{type: timeframe, gap_threshold_hours: 8.0}]
              default:
                strategy: {type: id_v2}
              overrides:
                - select: "data_source == 'gaia_archive'"
                  strategy: {type: gaia_archive, covariance_mode: full_matrix}

        A plan with only a ``default`` is the single-strategy case.

        Parameters
        ----------
        cfg : DictConfig
            The configuration node (typically ``cfg.weighting``).
        default_clustering : DictConfig | None
            Clustering used by entries that name none.

        Returns
        -------
        WeightEngine
            An engine driven by the configured plan.

        Raises
        ------
        ValueError
            If the config has no ``default`` entry.
        """
        min_sigma = float(OmegaConf.select(cfg, "min_sigma_arcsec", default=0.01))
        sigma_scale = float(OmegaConf.select(cfg, "sigma_scale", default=1.0))
        sigma_scale_select = OmegaConf.select(cfg, "sigma_scale_select", default=None)
        plan = compile_plan(cfg, default_clustering=default_clustering)
        logger.info(
            "WeightEngine: built a plan with %d override(s) from configuration.",
            len(plan.overrides),
        )
        return cls(
            plan=plan,
            min_sigma_arcsec=min_sigma,
            sigma_scale=sigma_scale,
            sigma_scale_select=sigma_scale_select,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
