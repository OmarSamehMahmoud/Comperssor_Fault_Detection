"""Conservative recording-quality gates for compressor acoustic analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from compressor_ai.audio import validate_audio


@dataclass(frozen=True)
class AudioQualityReport:
    """Measured recording quality; flags do not diagnose machine condition."""

    status: str
    duration_seconds: float
    rms: float
    peak: float
    clipping_fraction: float
    dc_offset: float
    flags: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def assess_audio_quality(
    samples: NDArray[np.generic],
    sample_rate: int,
    *,
    minimum_duration_seconds: float = 1.0,
    silence_rms_threshold: float = 1e-5,
    clipping_threshold: float = 0.999,
    maximum_clipping_fraction: float = 0.001,
    maximum_dc_offset: float = 0.05,
) -> AudioQualityReport:
    """Assess whether a recording is usable for downstream analysis.

    The thresholds are conservative defaults for normalized floating-point audio.
    A 'review' result is not proof of a defective compressor; it indicates that
    the recording should be checked before model inference.
    """
    audio = validate_audio(samples, sample_rate)
    if minimum_duration_seconds <= 0:
        raise ValueError("minimum_duration_seconds must be positive")
    if silence_rms_threshold < 0 or not 0 < clipping_threshold <= 1:
        raise ValueError("invalid amplitude thresholds")
    if not 0 <= maximum_clipping_fraction <= 1 or maximum_dc_offset < 0:
        raise ValueError("invalid quality thresholds")

    duration = float(audio.size / sample_rate)
    rms = float(np.sqrt(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))
    clipping_fraction = float(np.mean(np.abs(audio) >= clipping_threshold))
    dc_offset = float(np.mean(audio))

    flags: list[str] = []
    reject = False
    if duration < minimum_duration_seconds:
        flags.append("recording_too_short")
        reject = True
    if rms <= silence_rms_threshold:
        flags.append("silence_or_near_silence")
        reject = True
    if clipping_fraction > maximum_clipping_fraction:
        flags.append("clipping_detected")
    if abs(dc_offset) > maximum_dc_offset:
        flags.append("large_dc_offset")

    status = "reject" if reject else ("review" if flags else "pass")
    return AudioQualityReport(
        status=status,
        duration_seconds=duration,
        rms=rms,
        peak=peak,
        clipping_fraction=clipping_fraction,
        dc_offset=dc_offset,
        flags=tuple(flags),
    )
