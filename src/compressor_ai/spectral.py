"""Compact spectral descriptors for compressor acoustic research screening.

Band powers are descriptive signal measurements, not fault signatures.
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


def summarize_spectrum(samples: NDArray[np.generic], sample_rate: int) -> dict[str, object]:
    """Summarize averaged short-time power spectrum and normalized band energy."""
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise ValueError("samples must be non-empty and finite")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    frame_size = min(4096, audio.size)
    if frame_size < 32:
        raise ValueError("audio chunk is too short for spectral analysis")
    hop = max(1, frame_size // 2)
    if audio.size < frame_size:
        frames = audio[np.newaxis, :]
    else:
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
