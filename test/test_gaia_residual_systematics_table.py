"""Tests for the ``GaiaResidualSystematicsTable`` producer.

The producer reduces the five systematics diagnostics to one row per statistic
and scan-frame component.  The reductions themselves are covered by
``test_analysis_systematics.py``; what is under test here is the assembly: that
every diagnostic is represented, that a diagnostic which cannot be computed is
reported rather than dropped, and that the verdict column distinguishes a test
from a description.
"""

from __future__ import annotations

import numpy as np
import pytest
import tudatpy.estimation.observable_models_setup as settings
import tudatpy.estimation.observations as obs
from tudatpy.estimation.observable_models_setup import links

from orbitdet.analysis import ObservationAccess
from orbitdet.analysis.tables import GaiaResidualSystematicsTable
from orbitdet.preprocessing.schema import OBSERVATION_SET_INDEX_COLUMN, build_frame


def _record(epoch, scan_angle, g_mag=None):
    record = {
        "observed_object": "Triton",
        "observatory_code": "Gaia",
        "data_source": "gaia",
        "source_set_id": "gaia_triton",
        "reference": "ref",
        "observation_type": "absolute",
        "coordinate_kind": "ra_dec",
        "frame_center": "barycentric",
        "original_equinox": "J2000",
        "original_reference_frame": "astrometric",
        "original_reduction": "none",
        "receptor_type": "ccd",
        "epoch_tdb": epoch,
        "first_value": 2.0,
        "second_value": -0.3,
        "scan_angle": scan_angle,
    }
    if g_mag is not None:
        record["g_mag"] = g_mag
    return record


def _access(epochs, residuals, scan_angles=None, g_mags=None):
    """Build an access layer from per-observation ``(first, second)`` residuals."""
    epochs = list(epochs)
    residuals = np.asarray(residuals, dtype=float)
    scan_angles = [0.0] * len(epochs) if scan_angles is None else list(scan_angles)
    g_mags = [None] * len(epochs) if g_mags is None else list(g_mags)

    link_ends = {
        links.transmitter: links.body_origin_link_end_id("Triton"),
        links.receiver: links.body_reference_point_link_end_id("Earth", "SSB"),
    }
    single_set = obs.create_single_observation_set(
        settings.model_settings.ObservableType.angular_position_type,
        link_ends,
        [np.array([[0.5], [0.25]])] * len(epochs),
        epochs,
        links.LinkEndType.receiver,
    )
    single_set.set_residuals(residuals.ravel())
    single_set.set_tabulated_weights(np.ones(residuals.size))

    frame = build_frame(
        [
            _record(epoch, psi, mag)
            for epoch, psi, mag in zip(epochs, scan_angles, g_mags, strict=True)
        ]
    )
    frame[OBSERVATION_SET_INDEX_COLUMN] = np.zeros(len(epochs))
    return ObservationAccess.build(obs.ObservationCollection([single_set]), frame)


def _many_transits(n=30, seed=0):
    """Return epochs and residuals for ``n`` well-separated transits."""
    rng = np.random.default_rng(seed)
    epochs = np.arange(n, dtype=float) * 86400.0 * 10.0
    residuals = rng.normal(scale=1e-6, size=(n, 2))
    return epochs, residuals


class TestDiagnosticCoverage:
    def test_every_diagnostic_is_represented(self):
        epochs, residuals = _many_transits()
        frame = GaiaResidualSystematicsTable(_access(epochs, residuals))._build()

        assert set(frame["diagnostic"]) == {
            "autocorrelation",
            "semivariogram",
            "sine_scan",
            "periodogram",
            "magnitude",
        }

    def test_both_components_are_represented(self):
        epochs, residuals = _many_transits()
        frame = GaiaResidualSystematicsTable(_access(epochs, residuals))._build()

        assert set(frame["component"]) == {"Along-scan", "Across-scan"}

    def test_the_columns_are_the_declared_ones(self):
        epochs, residuals = _many_transits()
        frame = GaiaResidualSystematicsTable(_access(epochs, residuals))._build()

        assert list(frame.columns) == [
            "diagnostic",
            "component",
            "statistic",
            "value",
            "p_value",
            "n_transits",
            "verdict",
        ]


class TestVerdicts:
    def test_a_descriptive_statistic_has_no_verdict(self):
        # The nugget and the sill describe the series; they do not test it, so
        # calling them "not significant" would be misleading.
        epochs, residuals = _many_transits()
        frame = GaiaResidualSystematicsTable(_access(epochs, residuals))._build()
        nugget = frame.loc[frame["statistic"] == "nugget"].iloc[0]

        assert nugget["verdict"] == ""

    def test_a_test_with_a_p_value_gets_a_verdict(self):
        epochs, residuals = _many_transits()
        frame = GaiaResidualSystematicsTable(_access(epochs, residuals))._build()
        ljung = frame.loc[frame["statistic"] == "Ljung-Box Q"].iloc[0]

        assert ljung["verdict"] in {"significant", "not significant"}

    def test_an_uncomputable_diagnostic_is_undefined(self):
        # No photometry in the frame, so the magnitude diagnostic cannot run.
        epochs, residuals = _many_transits()
        frame = GaiaResidualSystematicsTable(_access(epochs, residuals))._build()
        magnitude = frame.loc[frame["diagnostic"] == "magnitude"].iloc[0]

        assert magnitude["verdict"] == "undefined"
        assert np.isnan(magnitude["value"])

    def test_the_alpha_is_configurable(self):
        epochs, residuals = _many_transits()
        strict = GaiaResidualSystematicsTable(_access(epochs, residuals), alpha=1e-12)._build()
        loose = GaiaResidualSystematicsTable(_access(epochs, residuals), alpha=0.999)._build()

        strict_significant = (strict["verdict"] == "significant").sum()
        loose_significant = (loose["verdict"] == "significant").sum()
        assert loose_significant >= strict_significant


class TestMagnitudeDiagnostic:
    def test_a_planted_correlation_is_recovered(self):
        # A residual that tracks the magnitude must show up as a significant
        # Pearson correlation with the right sign.
        n = 40
        epochs = np.arange(n, dtype=float) * 86400.0 * 10.0
        magnitudes = np.linspace(13.2, 13.4, n)
        # Along-scan is the second residual component; make it track the magnitude.
        residuals = np.column_stack([np.zeros(n), (magnitudes - 13.3) * 1e-5])

        frame = GaiaResidualSystematicsTable(
            _access(epochs, residuals, g_mags=magnitudes)
        )._build()
        along = frame.loc[
            (frame["diagnostic"] == "magnitude") & (frame["component"] == "Along-scan")
        ].iloc[0]

        assert along["value"] == pytest.approx(1.0, abs=1e-6)
        assert along["p_value"] < 1e-6
        assert along["verdict"] == "significant"

    def test_the_magnitude_column_is_configurable(self):
        n = 20
        epochs = np.arange(n, dtype=float) * 86400.0 * 10.0
        residuals = np.zeros((n, 2))

        frame = GaiaResidualSystematicsTable(
            _access(epochs, residuals), magnitude_column="g_mag_reduced"
        )._build()
        magnitude = frame.loc[frame["diagnostic"] == "magnitude"].iloc[0]

        assert "g_mag_reduced" in magnitude["statistic"]


class TestGuards:
    def test_a_collection_without_scan_angles_raises(self):
        # The transit decomposition is defined in the scan frame, so a
        # collection without scan angles cannot be summarised.
        access = _access([0.0, 1.0], [[1e-6, 2e-6], [3e-6, 4e-6]], scan_angles=[np.nan, np.nan])

        with pytest.raises(ValueError, match="no observation with a scan angle"):
            GaiaResidualSystematicsTable(access)._build()

    def test_too_few_transits_still_produces_rows(self):
        # A short series cannot support every diagnostic, but the table must
        # still list them so the gap is visible rather than absent.
        access = _access([0.0, 1.0], [[1e-6, 2e-6], [3e-6, 4e-6]])
        frame = GaiaResidualSystematicsTable(access)._build()

        assert len(frame) > 0
        assert set(frame["diagnostic"]) == {
            "autocorrelation",
            "semivariogram",
            "sine_scan",
            "periodogram",
            "magnitude",
        }
