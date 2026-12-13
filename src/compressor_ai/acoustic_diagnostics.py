"""Advanced descriptive compressor-acoustic signal analysis.

These outputs are signal descriptors and screening aids, not fault diagnoses.
The shaft-order profile uses a supplied average RPM; it is not tachometer-based
angle resampling and must not be described as true order tracking.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt


def _audio(samples: NDArray[np.generic], sample_rate: int) -> np.ndarray:
    data = np.asarray(samples, dtype=np.float64).reshape(-1)
    if data.size < 256:
        raise ValueError("at least 256 audio samples are required")
    if not np.all(np.isfinite(data)):
        raise ValueError("audio samples must be finite")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    return data


def _amplitude_spectrum(data: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    window = np.hanning(data.size)
    amplitude = np.abs(np.fft.rfft(data * window)) * (2.0 / max(np.sum(window), 1e-15))
    frequencies = np.fft.rfftfreq(data.size, 1.0 / sample_rate)
    return frequencies, amplitude


def harmonic_analysis(
    samples: NDArray[np.generic], sample_rate: int, rpm: float | None, *, max_order: int = 12
) -> dict[str, object]:
    """Measure peaks near integer shaft orders using the supplied average RPM."""
    data = _audio(samples, sample_rate)
    if max_order < 1 or max_order > 32:
        raise ValueError("max_order must be between 1 and 32")
    if rpm is None:
        return {
            "status": "rpm_required", "rpm": None, "shaft_frequency_hz": None,
            "harmonics": [], "interpretation": "Provide measured RPM to calculate shaft-order harmonic candidates.",
        }
    if not np.isfinite(rpm) or rpm <= 0 or rpm > 200000:
        raise ValueError("rpm must be finite and between 0 and 200000")
    frequencies, amplitude = _amplitude_spectrum(data, sample_rate)
    resolution = float(sample_rate / data.size)
    shaft_hz = float(rpm / 60.0)
    candidates = []
    for order in range(1, max_order + 1):
        target = shaft_hz * order
        if target >= sample_rate / 2:
            break
        tolerance = max(2.0 * resolution, target * 0.04)
        indices = np.flatnonzero(np.abs(frequencies - target) <= tolerance)
        if indices.size == 0:
            continue
        index = int(indices[np.argmax(amplitude[indices])])
        candidates.append({
            "order": order,
            "target_frequency_hz": float(target),
            "observed_peak_hz": float(frequencies[index]),
            "amplitude": float(amplitude[index]),
        })
    maximum = max((item["amplitude"] for item in candidates), default=0.0)
    for item in candidates:
        item["relative_amplitude"] = float(item["amplitude"] / maximum) if maximum > 0 else 0.0
    return {
        "status": "descriptive_shaft_order_harmonics" if candidates else "no_harmonics_in_band",
        "rpm": float(rpm), "shaft_frequency_hz": shaft_hz,
        "frequency_resolution_hz": resolution, "harmonics": candidates,
        "interpretation": (
            "Peaks near integer multiples of the supplied average shaft speed. "
            "This fixed-speed spectral estimate is not tachometer-based order tracking "
            "and is not a fault signature."
        ),
    }


def envelope_spectrum(
    samples: NDArray[np.generic], sample_rate: int, *,
    carrier_low_hz: float = 500.0, carrier_high_hz: float | None = None,
    max_peaks: int = 8,
) -> dict[str, object]:
    """Compute an envelope spectrum after a configurable high-frequency band-pass."""
    data = _audio(samples, sample_rate)
    nyquist = sample_rate / 2.0
    high = min(5000.0, nyquist * 0.90) if carrier_high_hz is None else float(carrier_high_hz)
    low = float(carrier_low_hz)
    if not 0 < low < high < nyquist:
        return {
            "status": "carrier_band_unavailable", "carrier_band_hz": None,
            "modulation_peaks": [],
            "interpretation": "The selected carrier band is outside the available Nyquist range.",
        }
    if max_peaks < 1 or max_peaks > 32:
        raise ValueError("max_peaks must be between 1 and 32")
    sos = butter(4, [low, high], btype="bandpass", fs=sample_rate, output="sos")
    pad_length = 3 * (2 * len(sos) + 1)
    if data.size <= pad_length:
        return {
            "status": "insufficient_duration", "carrier_band_hz": [low, high],
            "modulation_peaks": [],
            "interpretation": "Audio is too short for stable zero-phase envelope filtering.",
        }
    filtered = sosfiltfilt(sos, data)
    envelope = np.abs(hilbert(filtered))
    envelope = envelope - np.mean(envelope)
    frequencies, amplitude = _amplitude_spectrum(envelope, sample_rate)
    valid = (frequencies >= 1.0) & (frequencies <= min(1000.0, nyquist))
    if not np.any(valid) or float(np.max(amplitude[valid])) <= 1e-12:
        peaks = []
    else:
        valid_indices = np.flatnonzero(valid)
        peak_indices, _ = find_peaks(amplitude[valid], prominence=float(np.max(amplitude[valid])) * 0.02)
        ranked = sorted(valid_indices[peak_indices], key=lambda idx: amplitude[idx], reverse=True)[:max_peaks]
        peaks = [
            {"frequency_hz": float(frequencies[idx]), "amplitude": float(amplitude[idx])}
            for idx in ranked
        ]
    return {
        "status": "descriptive_envelope_spectrum",
        "carrier_band_hz": [low, high],
        "modulation_peaks": peaks,
        "interpretation": (
            "Envelope modulation peaks from the selected carrier band. Peaks can arise "
            "from many mechanical, process, electrical, or environmental sources; "
            "they are not component-fault labels."
        ),
    }


def spectral_kurtosis(
    samples: NDArray[np.generic], sample_rate: int, *, max_peaks: int = 8
) -> dict[str, object]:
    """Estimate excess spectral kurtosis across short-time power spectra."""
    data = _audio(samples, sample_rate)
    if max_peaks < 1 or max_peaks > 32:
        raise ValueError("max_peaks must be between 1 and 32")
    frame_size = min(2048, data.size)
    hop = max(1, frame_size // 2)
    starts = np.arange(0, data.size - frame_size + 1, hop)
    frames = np.stack([data[start:start + frame_size] for start in starts])
    window = np.hanning(frame_size)
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    mean_power = np.mean(power, axis=0)
    second_moment = np.mean(np.square(power), axis=0)
    ratio = second_moment / np.maximum(np.square(mean_power), 1e-24)
    excess = np.where(mean_power > 1e-18, ratio - 2.0, 0.0)
    frequencies = np.fft.rfftfreq(frame_size, 1.0 / sample_rate)
    valid = (frequencies >= 10.0) & (mean_power > max(float(np.max(mean_power)) * 1e-8, 1e-24))
    indices = np.flatnonzero(valid)
    ranked = sorted(indices, key=lambda idx: excess[idx], reverse=True)[:max_peaks]
    peaks = [
        {"frequency_hz": float(frequencies[idx]), "excess_kurtosis": float(excess[idx])}
        for idx in ranked
    ]
    return {
        "status": "descriptive_spectral_kurtosis",
        "frame_count": int(frames.shape[0]),
        "frequency_resolution_hz": float(sample_rate / frame_size),
        "highest_excess_kurtosis": float(max((item["excess_kurtosis"] for item in peaks), default=0.0)),
        "peaks": peaks,
        "interpretation": (
            "High excess spectral kurtosis indicates frequency-localized non-Gaussian or "
            "intermittent energy in this window. It is sensitive to noise and operating "
            "conditions and does not identify a fault."
        ),
    }


def analyze_acoustic_signatures(
    samples: NDArray[np.generic], sample_rate: int, rpm: float | None
) -> dict[str, object]:
    """Return bounded advanced signal descriptors for one audio window."""
    data = _audio(samples, sample_rate)
    return {
        "status": "research_signal_descriptors_only",
        "harmonic_analysis": harmonic_analysis(data, sample_rate, rpm),
        "envelope_spectrum": envelope_spectrum(data, sample_rate),
        "spectral_kurtosis": spectral_kurtosis(data, sample_rate),
        "shaft_order_note": (
            "This is not tachometer-based order tracking: no tachometer pulse, "
            "angle resampling, or speed-variation compensation is performed."
        ),
        "fault_diagnosis": None,
    }
