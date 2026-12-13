import numpy as np
import pytest

from compressor_ai.spectral import summarize_spectrogram, summarize_spectrum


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


def test_spectrogram_is_bounded_and_places_tone_in_frequency_axis():
    sample_rate = 16000
    time = np.arange(sample_rate * 2) / sample_rate
    result = summarize_spectrogram(0.5 * np.sin(2 * np.pi * 2000 * time), sample_rate)
    assert result["status"] == "descriptive_time_frequency_spectrogram"
    assert result["frequency_bin_count"] <= 48
    assert result["time_bin_count"] <= 64
    assert len(result["values"]) == result["frequency_bin_count"]
    assert all(len(row) == result["time_bin_count"] for row in result["values"])
    peak_row = int(np.argmax(np.mean(result["values"], axis=1)))
    assert result["frequency_bins_hz"][peak_row] == pytest.approx(2000, abs=300)
    assert max(max(row) for row in result["values"]) == pytest.approx(1.0)


def test_spectrogram_silence_returns_zero_energy_map():
    result = summarize_spectrogram(np.zeros(16000), 16000)
    assert result["status"] == "insufficient_spectral_energy"
    assert all(value == 0.0 for row in result["values"] for value in row)


@pytest.mark.parametrize(
    ("samples", "sample_rate", "kwargs"),
    [
        (np.array([]), 16000, {}),
        (np.ones(100), 0, {}),
        (np.ones(100), 16000, {"max_frequency_bins": 0}),
        (np.ones(32), 16000, {}),
        (np.array([np.inf] * 100), 16000, {}),
    ],
)
def test_spectrogram_rejects_invalid_input(samples, sample_rate, kwargs):
    with pytest.raises(ValueError):
        summarize_spectrogram(samples, sample_rate, **kwargs)
