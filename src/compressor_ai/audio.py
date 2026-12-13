"""Audio loading, validation, and framing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray


@dataclass(frozen=True)
class AudioRecording:
    samples: NDArray[np.float64]
    sample_rate: int
    source: str | None = None

    @property
    def duration_seconds(self) -> float:
        return float(self.samples.shape[0] / self.sample_rate)


def validate_audio(samples: NDArray[np.generic], sample_rate: int) -> NDArray[np.float64]:
    """Validate audio samples and return float64 mono data."""
    audio = np.asarray(samples)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if audio.size == 0:
        raise ValueError("audio must contain at least one sample")
    if audio.ndim not in (1, 2):
        raise ValueError("audio must be a 1D mono or 2D multichannel array")
    if not np.issubdtype(audio.dtype, np.number):
        raise ValueError("audio samples must be numeric")
    audio = audio.astype(np.float64, copy=False)
    if not np.all(np.isfinite(audio)):
        raise ValueError("audio samples must be finite")
    if audio.ndim == 2:
        if audio.shape[1] == 0:
            raise ValueError("audio must contain at least one channel")
        audio = np.mean(audio, axis=1)
    return np.ascontiguousarray(audio)


def load_audio(path: str | Path) -> AudioRecording:
    """Load a WAV/FLAC file using soundfile and validate its samples."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    samples, sample_rate = sf.read(file_path, dtype="float64", always_2d=False)
    mono = validate_audio(samples, int(sample_rate))
    return AudioRecording(samples=mono, sample_rate=int(sample_rate), source=str(file_path))


def frame_audio(
    samples: NDArray[np.generic],
    frame_length: int,
    hop_length: int | None = None,
) -> NDArray[np.float64]:
    """Split audio into frames; discard an incomplete trailing frame."""
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("samples must be a non-empty 1D array")
    if frame_length <= 0:
        raise ValueError("frame_length must be positive")
    hop = frame_length if hop_length is None else hop_length
    if hop <= 0:
        raise ValueError("hop_length must be positive")
    if audio.size < frame_length:
        raise ValueError("audio is shorter than one complete frame")
    starts = np.arange(0, audio.size - frame_length + 1, hop)
    return np.stack([audio[start : start + frame_length] for start in starts])
