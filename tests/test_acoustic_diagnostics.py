from __future__ import annotations

import numpy as np
import pytest

from compressor_ai.acoustic_diagnostics import (
    analyze_acoustic_signatures,
    envelope_spectrum,
    harmonic_analysis,
    spectral_kurtosis,
)


def test_harmonic_analysis_finds_shaft_order_peaks():
    rate = 16000
    time = np.arange(rate * 2) / rate
    signal = sum((0.4 / order) * np.sin(2 * np.pi * (30 * order) * time)
                 for order in range(1, 7))
    result = harmonic_analysis(signal, rate, 1800)
    assert result["status"] == "descriptive_shaft_order_harmonics"
    assert result["shaft_frequency_hz"] == pytest.approx(30)
    found = {item["order"]: item for item in result["harmonics"]}
    assert {1, 2, 3, 4, 5, 6}.issubset(found)
    assert found[1]["observed_peak_hz"] == pytest.approx(30, abs=1)


def test_harmonic_analysis_requires_rpm_and_validates_it():
    signal = np.sin(2 * np.pi * 100 * np.arange(8000) / 8000)
    assert harmonic_analysis(signal, 8000, None)["status"] == "rpm_required"
    with pytest.raises(ValueError):
        harmonic_analysis(signal, 8000, 0)


def test_envelope_spectrum_detects_amplitude_modulation():
    rate = 16000
    time = np.arange(rate * 2) / rate
    modulation = 1 + 0.65 * np.sin(2 * np.pi * 30 * time)
    signal = modulation * np.sin(2 * np.pi * 2000 * time)
    result = envelope_spectrum(signal, rate)
    assert result["status"] == "descriptive_envelope_spectrum"
    assert result["carrier_band_hz"] == [500.0, 5000.0]
    assert result["modulation_peaks"]
    assert result["modulation_peaks"][0]["frequency_hz"] == pytest.approx(30, abs=1)


def test_envelope_spectrum_reports_unavailable_band_below_nyquist():
    signal = np.sin(2 * np.pi * 1000 * np.arange(8000) / 8000)
    result = envelope_spectrum(signal, 8000)
    assert result["status"] == "carrier_band_unavailable"
    assert result["modulation_peaks"] == []


def test_spectral_kurtosis_is_bounded_and_finite():
    rate = 16000
    time = np.arange(rate * 2) / rate
    signal = np.sin(2 * np.pi * 900 * time)
    signal[::997] += 2.0
    result = spectral_kurtosis(signal, rate)
    assert result["status"] == "descriptive_spectral_kurtosis"
    assert result["frame_count"] > 1
    assert len(result["peaks"]) <= 8
    assert np.isfinite(result["highest_excess_kurtosis"])


@pytest.mark.parametrize("signal", [np.array([]), np.array([np.nan] * 300)])
def test_advanced_analysis_rejects_invalid_audio(signal):
    with pytest.raises(ValueError):
        analyze_acoustic_signatures(signal, 16000, 1800)


def test_combined_diagnostics_never_emits_a_fault_label():
    rate = 16000
    time = np.arange(rate * 2) / rate
    signal = np.sin(2 * np.pi * 30 * time) + 0.2 * np.sin(2 * np.pi * 2000 * time)
    result = analyze_acoustic_signatures(signal, rate, 1800)
    assert result["status"] == "research_signal_descriptors_only"
    assert result["fault_diagnosis"] is None
    assert "not" in result["shaft_order_note"]
