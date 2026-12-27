"""Table producers built on the analysis access layer.

The :class:`Table` base mirrors :class:`orbitdet.visualization.base.Plot`: a
subclass builds a :class:`pandas.DataFrame` and the base publishes it as CSV and
Markdown, plus LaTeX when the table carries a
:class:`~orbitdet.analysis.tables.latex.LatexTableWriter`.

See :mod:`orbitdet.analysis.tables.residual_summary` for the observation tables
and :mod:`orbitdet.analysis.tables.parameter_table` for the estimation table.
"""

from .base import Table
from .bibliography import COLUMNS as BIBLIOGRAPHY_COLUMNS
from .bibliography import BibliographyTable
from .config import (
    DEFAULT_STYLE,
    WRITER_STYLES,
    attach_table_config,
    build_writer,
    build_writers,
    resolve_table_builder,
)
from .correction_impact import COLUMNS as CORRECTION_IMPACT_COLUMNS
from .correction_impact import CorrectionImpactTable
from .gaia_residual_systematics import (
    COLUMNS as GAIA_RESIDUAL_SYSTEMATICS_COLUMNS,
)
from .gaia_residual_systematics import GaiaResidualSystematicsTable
from .gaia_transit_error_components import (
    COLUMNS as GAIA_TRANSIT_ERROR_COLUMNS,
)
from .gaia_transit_error_components import GaiaTransitErrorComponentsTable
from .goodness_of_fit import GoodnessOfFitTable, build_goodness_of_fit_frame
from .latex import AATableWriter, LatexTableWriter, escape_latex
from .observation_nights import COLUMNS as OBSERVATION_NIGHTS_COLUMNS
from .observation_nights import ObservationNightCountTable
from .outlier_rejection_summary import COLUMNS as OUTLIER_REJECTION_COLUMNS
from .outlier_rejection_summary import OutlierRejectionTable
from .parameter_table import (
    COLUMNS as PARAMETER_COLUMNS,
)
from .parameter_table import (
    DEFAULT_PARAMETER_NAMES,
    EstimationParameterTable,
    build_parameter_frame,
)
from .postfit_residual_summary import COLUMNS as POSTFIT_RESIDUAL_COLUMNS
from .postfit_residual_summary import PostfitResidualSummaryTable
from .prefit_residual_summary import COLUMNS as PREFIT_RESIDUAL_COLUMNS
from .prefit_residual_summary import PrefitResidualSummaryTable, component_labels
from .residual_summary import (
    ObservatoryResidualSummary,
    ResidualSummary,
    SourceResidualSummary,
)
from .sweep_comparison import (
    COMPARISON_COLUMNS,
    SweepComparisonTable,
    build_sweep_frame,
    read_convergence,
    specification_cells,
    specification_columns,
    summarise_fit,
)
from .view import TableView
from .weight_assignment import (
    COLUMNS as WEIGHT_ASSIGNMENT_COLUMNS,
)
from .weight_assignment import (
    OVERVIEW_COLUMNS as WEIGHT_OVERVIEW_COLUMNS,
)
from .weight_assignment import (
    WeightAssignmentTable,
    WeightOverviewTable,
    build_weight_assignment_frame,
    build_weight_overview_frame,
)
from .weight_summary import WeightSummary, coordinate_axis_labels
from .weighting_sensitivity import (
    COLUMNS as WEIGHTING_SENSITIVITY_COLUMNS,
)
from .weighting_sensitivity import (
    WeightingSensitivityTable,
    build_weighting_sensitivity_frame,
)

__all__ = [
    "Table",
    "LatexTableWriter",
    "AATableWriter",
    "escape_latex",
    "WRITER_STYLES",
    "DEFAULT_STYLE",
    "attach_table_config",
    "build_writer",
    "build_writers",
    "resolve_table_builder",
    "TableView",
    "BibliographyTable",
    "BIBLIOGRAPHY_COLUMNS",
    "CorrectionImpactTable",
    "CORRECTION_IMPACT_COLUMNS",
    "EstimationParameterTable",
    "GoodnessOfFitTable",
    "build_goodness_of_fit_frame",
    "build_parameter_frame",
    "DEFAULT_PARAMETER_NAMES",
    "PARAMETER_COLUMNS",
    "GaiaTransitErrorComponentsTable",
    "GAIA_TRANSIT_ERROR_COLUMNS",
    "GaiaResidualSystematicsTable",
    "GAIA_RESIDUAL_SYSTEMATICS_COLUMNS",
    "ObservationNightCountTable",
    "OBSERVATION_NIGHTS_COLUMNS",
    "OutlierRejectionTable",
    "OUTLIER_REJECTION_COLUMNS",
    "PostfitResidualSummaryTable",
    "POSTFIT_RESIDUAL_COLUMNS",
    "PrefitResidualSummaryTable",
    "PREFIT_RESIDUAL_COLUMNS",
    "component_labels",
    "ResidualSummary",
    "SourceResidualSummary",
    "ObservatoryResidualSummary",
    "WeightSummary",
    "coordinate_axis_labels",
    "WeightAssignmentTable",
    "WEIGHT_ASSIGNMENT_COLUMNS",
    "WeightOverviewTable",
    "WEIGHT_OVERVIEW_COLUMNS",
    "build_weight_assignment_frame",
    "build_weight_overview_frame",
    "WeightingSensitivityTable",
    "WEIGHTING_SENSITIVITY_COLUMNS",
    "build_weighting_sensitivity_frame",
    "SweepComparisonTable",
    "COMPARISON_COLUMNS",
    "build_sweep_frame",
    "read_convergence",
    "specification_cells",
    "specification_columns",
    "summarise_fit",
]
