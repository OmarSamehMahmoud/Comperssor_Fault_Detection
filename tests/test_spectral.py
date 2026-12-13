import numpy as np
import pytest

from compressor_ai.spectral import summarize_spectrum


def test_spectrum_places_a_tone_in_the_expected_band():
    sample_rate = 16000
    time = np.arange(sample_rate * 2) / sample_rate
    result = summarize_spectrum(0.4 * np.sin(2 * np.pi * 1000 * time), sample_rate)
    assert result["status"] == "descriptive_spectral_summary"
    assert result["frame_count"] >= 1
    assert result["spectral_centroid_hz"] == pytest.approx(1000, abs=20)
    bands = {item["band"]: item["energy_ratio"] for item in result["band_energy_ratio"]}
    assert bands["0.5-2 kHz"] > 0.95


def test_spectrum_limits_bands_to_nyquist():
    result = summarize_spectrum(np.sin(2 * np.pi * 500 * np.arange(8000) / 8000), 8000)
    assert all(item["upper_hz"] <= 4000 for item in result["band_energy_ratio"])
    assert "10-20 kHz" not in {item["band"] for item in result["band_energy_ratio"]}


def test_silent_audio_has_no_usable_spectral_energy():
    result = summarize_spectrum(np.zeros(8000), 8000)
    assert result["status"] == "insufficient_spectral_energy"
    assert result["band_energy_ratio"] == []


@pytest.mark.parametrize(
    ("samples", "sample_rate"),
    [(np.array([]), 8000), (np.ones(100), 0), (np.array([np.nan] * 100), 8000)],
)
def test_spectrum_rejects_invalid_input(samples, sample_rate):
    with pytest.raises(ValueError):
        summarize_spectrum(samples, sample_rate)
