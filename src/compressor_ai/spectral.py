"""Compact spectral descriptors for compressor acoustic research screening.

Band powers and spectrograms describe the signal; they are not fault signatures.
"""

import numpy as np  # noqa: I001
from numpy.typing import NDArray


BANDS_HZ = (
    (20.0, 100.0, "20-100 Hz"),
    (100.0, 500.0, "100-500 Hz"),
    (500.0, 2000.0, "0.5-2 kHz"),
    (2000.0, 5000.0, "2-5 kHz"),
    (5000.0, 10000.0, "5-10 kHz"),
    (10000.0, 20000.0, "10-20 kHz"),
)


def _audio_array(samples: NDArray[np.generic], sample_rate: int) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise ValueError("samples must be non-empty and finite")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    return audio


def summarize_spectrum(samples: NDArray[np.generic], sample_rate: int) -> dict[str, object]:
    """Summarize averaged short-time power spectrum and normalized band energy."""
    audio = _audio_array(samples, sample_rate)
    frame_size = min(4096, audio.size)
    if frame_size < 32:
        raise ValueError("audio chunk is too short for spectral analysis")
    hop = max(1, frame_size // 2)
    starts = range(0, audio.size - frame_size + 1, hop)
    frames = np.stack([audio[start:start + frame_size] for start in starts])
    window = np.hanning(frame_size)
    spectrum = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    power = np.mean(spectrum, axis=0)
    frequencies = np.fft.rfftfreq(frame_size, d=1.0 / sample_rate)
    total_power = float(np.sum(power))
    if total_power <= 0.0:
        return {
            "status": "insufficient_spectral_energy",
            "frame_count": int(frames.shape[0]),
            "frequency_resolution_hz": float(sample_rate / frame_size),
            "spectral_centroid_hz": 0.0,
            "rolloff_85_hz": 0.0,
            "spectral_flatness": 0.0,
            "band_energy_ratio": [],
            "interpretation": "No usable spectral energy was measured; no fault inference is made.",
        }

    magnitude = np.sqrt(power)
    magnitude_sum = float(np.sum(magnitude))
    centroid = float(np.sum(frequencies * magnitude) / max(magnitude_sum, 1e-15))
    cumulative = np.cumsum(power)
    rolloff_index = min(int(np.searchsorted(cumulative, total_power * 0.85)), len(frequencies) - 1)
    positive_power = power[frequencies > 0]
    flatness = 0.0
    if positive_power.size and np.all(positive_power > 0):
        flatness = float(np.exp(np.mean(np.log(positive_power))) / np.mean(positive_power))

    nyquist = sample_rate / 2.0
    bands = []
    for low, high, label in BANDS_HZ:
        upper = min(high, nyquist)
        if upper <= low:
            continue
        mask = (frequencies >= low) & (frequencies < upper)
        energy = float(np.sum(power[mask]))
        bands.append({
            "band": label,
            "lower_hz": low,
            "upper_hz": upper,
            "energy_ratio": energy / total_power,
        })

    return {
        "status": "descriptive_spectral_summary",
        "frame_count": int(frames.shape[0]),
        "frequency_resolution_hz": float(sample_rate / frame_size),
        "spectral_centroid_hz": centroid,
        "rolloff_85_hz": float(frequencies[rolloff_index]),
        "spectral_flatness": flatness,
        "band_energy_ratio": bands,
        "interpretation": (
            "Descriptive spectrum only. Band energy is not a compressor fault label; "
            "compare recordings only with matched microphone, RPM, load, and operating condition."
        ),
    }


def summarize_spectrogram(
    samples: NDArray[np.generic],
    sample_rate: int,
    *,
    max_frequency_bins: int = 48,
    max_time_bins: int = 64,
) -> dict[str, object]:
    """Return a bounded, normalized time-frequency map for visualization.

    Values are normalized log-power in [0, 1], with 1 representing the
    strongest cell in this chunk and 0 representing at least 60 dB below it.
    Frequency rows are ascending from low to high; time columns are ascending.
    This is descriptive signal analysis, not a learned fault signature.
    """
    audio = _audio_array(samples, sample_rate)
    if max_frequency_bins < 1 or max_time_bins < 1:
        raise ValueError("spectrogram dimensions must be positive")
    frame_size = min(2048, audio.size)
    if frame_size < 64:
        raise ValueError("audio chunk is too short for spectrogram analysis")
    hop = max(1, frame_size // 2)
    starts = range(0, audio.size - frame_size + 1, hop)
    frames = np.stack([audio[start:start + frame_size] for start in starts])
    window = np.hanning(frame_size)
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(frame_size, d=1.0 / sample_rate)
    frame_times = (np.asarray(list(starts), dtype=np.float64) + frame_size / 2) / sample_rate
    frequency_groups = np.array_split(np.arange(power.shape[1]), min(max_frequency_bins, power.shape[1]))
    time_groups = np.array_split(np.arange(power.shape[0]), min(max_time_bins, power.shape[0]))
    reduced = np.asarray([
        [float(np.mean(power[np.ix_(time_group, frequency_group)])) for time_group in time_groups]
        for frequency_group in frequency_groups
    ], dtype=np.float64)
    peak_power = float(np.max(reduced)) if reduced.size else 0.0
    if peak_power <= 0.0:
        values = np.zeros_like(reduced)
        status = "insufficient_spectral_energy"
    else:
        decibels = 10.0 * np.log10(np.maximum(reduced, peak_power * 1e-6) / peak_power)
        values = np.clip((decibels + 60.0) / 60.0, 0.0, 1.0)
        status = "descriptive_time_frequency_spectrogram"
    frequency_centers = [float(np.mean(frequencies[group])) for group in frequency_groups]
    time_centers = [float(np.mean(frame_times[group])) for group in time_groups]
    return {
        "status": status,
        "frequency_bins_hz": frequency_centers,
        "time_bins_seconds": time_centers,
        "values": values.tolist(),
        "frequency_bin_count": len(frequency_centers),
        "time_bin_count": len(time_centers),
        "normalization": "chunk_relative_log_power_60dB",
        "interpretation": (
            "Time-frequency visualization only. It is normalized within this chunk, "
            "not comparable as an absolute level across recordings, and does not identify faults."
        ),
    }


def detect_spectral_peaks(
    samples: NDArray[np.generic],
    sample_rate: int,
    *,
    max_peaks: int = 30,
) -> dict[str, object]:
    """Return strongest local maxima from the averaged spectrum.

    Peak ranking is descriptive and intentionally has no universal amplitude
    threshold. Peaks are not fault evidence without context and validation.
    """
    audio = _audio_array(samples, sample_rate)
    if isinstance(max_peaks, bool) or not isinstance(max_peaks, int) or not 1 <= max_peaks <= 200:
        raise ValueError("max_peaks must be an integer between 1 and 200")
    frame_size = min(8192, audio.size)
    if frame_size < 32:
        raise ValueError("audio chunk is too short for peak analysis")
    hop = max(1, frame_size // 2)
    starts = range(0, audio.size - frame_size + 1, hop)
    frames = np.stack([audio[start:start + frame_size] for start in starts])
    window = np.hanning(frame_size)
    power = np.mean(np.abs(np.fft.rfft(frames * window, axis=1)) ** 2, axis=0)
    frequencies = np.fft.rfftfreq(frame_size, d=1.0 / sample_rate)
    if power.size < 3 or float(np.max(power)) <= 0:
        return {
            "status": "insufficient_spectral_energy",
            "frequency_resolution_hz": float(sample_rate / frame_size),
            "peaks": [],
        }
    indices = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])) + 1
    indices = indices[frequencies[indices] > 0]
    ranked = sorted(indices.tolist(), key=lambda index: float(power[index]), reverse=True)[:max_peaks]
    strongest = float(np.max(power))
    peaks = [
        {
            "frequency_hz": float(frequencies[index]),
            "relative_power": float(power[index] / strongest),
        }
        for index in ranked
    ]
    return {
        "status": "descriptive_spectral_peak_list",
        "frequency_resolution_hz": float(sample_rate / frame_size),
        "peaks": peaks,
        "interpretation": (
            "Peaks are ranked local maxima from this recording. No universal amplitude "
            "threshold is applied; a listed peak is not evidence of a fault."
        ),
    }
