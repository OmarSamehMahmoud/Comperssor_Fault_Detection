"""Deterministic acoustic feature extraction for framed audio."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FEATURE_NAMES = (
    "rms",
    "peak",
    "zero_crossing_rate",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
)


def extract_features(
    frames: NDArray[np.generic], sample_rate: int
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Return one feature row per frame and the corresponding feature names."""
    data = np.asarray(frames, dtype=np.float64)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("frames must be a non-empty 2D array")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not np.all(np.isfinite(data)):
        raise ValueError("frames must contain only finite values")

    rms = np.sqrt(np.mean(np.square(data), axis=1))
    peak = np.max(np.abs(data), axis=1)
    signs = np.signbit(data)
    zcr = (
        np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
        if data.shape[1] > 1
        else np.zeros(data.shape[0])
    )

    window = np.hanning(data.shape[1])
    spectrum = np.abs(np.fft.rfft(data * window, axis=1))
    frequencies = np.fft.rfftfreq(data.shape[1], d=1.0 / sample_rate)
    magnitude_sum = np.sum(spectrum, axis=1)
    safe_sum = np.where(magnitude_sum == 0.0, 1.0, magnitude_sum)
    centroid = np.sum(spectrum * frequencies, axis=1) / safe_sum
    bandwidth = np.sqrt(
        np.sum(
            spectrum * np.square(frequencies[np.newaxis, :] - centroid[:, np.newaxis]),
            axis=1,
        )
        / safe_sum
    )
    features = np.column_stack((rms, peak, zcr, centroid, bandwidth))
    return features.astype(np.float64), FEATURE_NAMES
