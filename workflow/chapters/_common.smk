""" Constants shared by more than one chapter.

This file declares no rules.  It sorts before every other chapter in the
``workflow/chapters/*.smk`` glob, so the names below are defined by the time a
chapter that uses them is included.

Only put something here when two or more chapters need it.  A constant that one
chapter owns belongs in that chapter, next to the rules that read it.
"""

import pandas as pd
from snakemake.utils import Paramspace

from orbitdet.sweep_slugs import parameter_keys, slugify_columns

#: The pole models the initial state is fitted for, from the workflow config.
#: The pole comparison and initial state estimation stages read the same list.
POLE_MODELS = config["pole_models"]

#: The initial state estimation is its own stage, see
#: workflow/chapters/initial_state_estimation.smk.  The GM sweep and the
#: parameter sweeps consume its artifacts.
INITIAL_ESTIMATION_FOLDER = f"{RESULTS_ROOT}/initial_state_estimation"

#: LaTeX styles every table is written in.  Must match the ``writer.styles``
#: list in the table configs under ``conf/<stage>/``.
TABLE_STYLES = ["booktabs", "aa"]

#: The parameter-combination sweep stage.  The GM sweep chapter reads the
#: gravity group's fits from here rather than running its own.
PARAMETER_SWEEP_FOLDER = f"{RESULTS_ROOT}/parameter_sweeps"

#: The sweep chapter's own observation collection.  It is deliberately not
#: ``INITIAL_ESTIMATION_FOLDER``: that folder belongs to another chapter, and
#: reading from it would put that chapter's rules in the sweep's DAG.  The
#: sweep builds the collection it consumes, and the GM sweep chapter reads the
#: same one because it scores the same fits.
PARAMETER_SWEEP_COLLECTION_FOLDER = f"{PARAMETER_SWEEP_FOLDER}/observation_collection"

#: The parameter-combination sweep groups.  One CSV per group: a row per fit, a
#: column per parameter, True meaning that fit estimates it.
SWEEP_GROUPS = ["gravity", "pole"]

#: The truth table of each sweep group, as a Paramspace over its CSV.  The
#: ``sweep_spec`` wildcard is the row, e.g. ``muN-True_muT-False_j2j4-False``.
#:
#: The columns are renamed to the short file-name tokens of
#: :mod:`orbitdet.sweep_slugs` before the Paramspace is built: the CSV keeps the
#: Hydra config keys, but a folder named after them overruns the 150-character
#: limit of the flat figure upload.  :func:`sweep_parameters` translates a
#: wildcard back, so the estimation override is still built from config keys.
SWEEP_PARAMSPACES = {
    group: Paramspace(
        slugify_columns(pd.read_csv(f"conf/parameter_sweeps/{group}.csv")),
        filename_params="*",
        single_wildcard="sweep_spec",
        # ``~`` is Paramspace's default, but Hydra's override grammar rejects it.
        param_sep="-",
    )
    for group in SWEEP_GROUPS
}


def sweep_parameters(group: str, wildcards) -> dict[str, object]:
    """Return the parameter set one ``sweep_spec`` wildcard selects, by config key."""
    return parameter_keys(SWEEP_PARAMSPACES[group].instance(wildcards))
