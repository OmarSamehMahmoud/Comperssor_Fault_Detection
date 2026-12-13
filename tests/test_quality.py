import numpy as np
import pytest

from compressor_ai.quality import assess_audio_quality


def test_clean_signal_passes_quality_gate():
    rate = 16000
    time = np.arange(rate * 2) / rate
    report = assess_audio_quality(0.2 * np.sin(2 * np.pi * 440 * time), rate)
    assert report.status == "pass"
    assert report.flags == ()
    assert report.duration_seconds == pytest.approx(2.0)


def test_silence_is_rejected_not_called_healthy():
    report = assess_audio_quality(np.zeros(16000), 16000)
    assert report.status == "reject"
    assert "silence_or_near_silence" in report.flags


def test_short_recording_is_rejected():
    report = assess_audio_quality(np.ones(100), 16000)
    assert report.status == "reject"
    assert "recording_too_short" in report.flags


def test_clipping_and_dc_offset_require_review():
    signal = np.full(16000, 0.2)
    signal[:100] = 1.0
    report = assess_audio_quality(signal, 16000)
    assert report.status == "review"
    assert "clipping_detected" in report.flags
    assert "large_dc_offset" in report.flags


def test_invalid_audio_is_rejected_by_validation():
    with pytest.raises(ValueError, match="finite"):
        assess_audio_quality(np.array([0.0, np.nan]), 16000)


def test_custom_duration_threshold_must_be_positive():
    with pytest.raises(ValueError, match="minimum_duration"):
        assess_audio_quality(np.ones(16000), 16000, minimum_duration_seconds=0)
