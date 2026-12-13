import numpy as np
import pytest

from compressor_ai.audio import frame_audio, validate_audio


def test_validate_audio_accepts_mono():
    result = validate_audio(np.array([0, 1, -1]), 16000)
    assert result.dtype == np.float64
    assert result.shape == (3,)


def test_validate_audio_downmixes_stereo():
    stereo = np.array([[1.0, -1.0], [0.5, 0.5]])
    np.testing.assert_allclose(validate_audio(stereo, 48000), [0.0, 0.5])


@pytest.mark.parametrize("rate", [0, -1])
def test_validate_audio_rejects_invalid_sample_rate(rate):
    with pytest.raises(ValueError):
        validate_audio(np.ones(10), rate)


def test_validate_audio_rejects_nan():
    with pytest.raises(ValueError, match="finite"):
        validate_audio(np.array([0.0, np.nan]), 16000)


def test_frame_audio_returns_expected_frames():
    frames = frame_audio(np.arange(10), frame_length=4, hop_length=3)
    np.testing.assert_array_equal(frames, [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]])


def test_frame_audio_rejects_short_input():
    with pytest.raises(ValueError):
        frame_audio(np.arange(3), frame_length=4)
