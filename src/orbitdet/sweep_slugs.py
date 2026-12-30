"""Short file-name vocabulary for the parameter-combination sweeps.

The sweep's truth table is a CSV whose columns are the Hydra config keys under
``estimation.parameters_to_estimate``.  Those keys are descriptive, and spelling
them out in a fit's folder name makes the path unusable: the pole group's
all-false row is 160 characters before the rule prefix and the ``.pdf`` suffix
are added, which overruns the 150-character limit of the flat figure upload.

The CSV therefore keeps the config keys and only the *file name* is abbreviated.
:data:`PARAMETER_SLUGS` is the whole vocabulary; a column without an entry is a
mistake rather than something to fall back on, so :func:`slugify_columns` raises.

This module deliberately imports no TudatPy: the Snakefile reads it while parsing
the workflow, and pulling the simulation stack in at that point would slow every
invocation.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

__all__ = [
    "PARAMETER_SLUGS",
    "SLUG_PARAMETERS",
    "parameter_keys",
    "slugify_columns",
    "specification_slug",
]

#: Config key -> file-name token.  The tokens are short enough that a whole
#: specification fits in a figure name, and unambiguous enough to read: the
#: ``muN`` / ``muT`` pair matches the ``mu_N`` / ``mu_T`` names the parameter
#: tables already use for the two gravitational parameters.
#:
#: A token must not contain ``_``: that is the separator between fields of the
#: slug, so an underscore inside a token would make the slug ambiguous.
PARAMETER_SLUGS: dict[str, str] = {
    "iau_rotation_model_pole": "pole",
    "iau_rotation_model_pole_rate": "rate",
    "iau_rotation_model_pole_librations_order1": "libr1",
    "iau_rotation_model_pole_librations_order2": "libr2",
    "neptune_GM": "muN",
    "triton_GM": "muT",
    "neptune_j2_j4": "j2j4",
}

#: File-name token -> config key, the inverse of :data:`PARAMETER_SLUGS`.
SLUG_PARAMETERS: dict[str, str] = {slug: key for key, slug in PARAMETER_SLUGS.items()}


def slugify_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return *frame* with its parameter columns renamed to file-name tokens.

    Parameters
    ----------
    frame : pandas.DataFrame
        A sweep truth table, one column per parameter.

    Returns
    -------
    pandas.DataFrame
        The same rows, with the columns renamed.

    Raises
    ------
    ValueError
        If a column has no entry in :data:`PARAMETER_SLUGS`.  A new parameter
        must be given a token rather than silently producing a long path.
    """
    unknown = [column for column in frame.columns if column not in PARAMETER_SLUGS]
    if unknown:
        raise ValueError(
            f"Sweep columns without a file-name token: {unknown}. "
            "Add them to orbitdet.sweep_slugs.PARAMETER_SLUGS."
        )
    return frame.rename(columns=PARAMETER_SLUGS)


def parameter_keys(row: Mapping[str, object]) -> dict[str, object]:
    """Return one slug-keyed truth-table row in config-key vocabulary.

    The estimation override is built from config keys, so a row read back out of
    a ``sweep_spec`` wildcard has to be translated before it is passed to Hydra.
    """
    return {SLUG_PARAMETERS[slug]: value for slug, value in row.items()}


def specification_slug(row: Mapping[str, object]) -> str:
    """Return the folder name of one fit, from a config-keyed CSV row.

    This is the same string ``Paramspace`` builds for the ``sweep_spec``
    wildcard, so a fit's folder and its wildcard cannot drift apart.
    """
    return "_".join(f"{PARAMETER_SLUGS[column]}-{value}" for column, value in row.items())
