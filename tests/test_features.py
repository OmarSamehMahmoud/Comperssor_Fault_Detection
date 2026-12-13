import numpy as np
import pytest

from compressor_ai.features import FEATURE_NAMES, extract_features


def test_feature_extraction_shape_and_names():
    frames = np.zeros((3, 1024))
    features, names = extract_features(frames, sample_rate=16000)
    assert features.shape == (3, len(FEATURE_NAMES))
    assert names == FEATURE_NAMES
    assert np.all(np.isfinite(features))


def test_sine_wave_has_expected_rms_and_centroid():
    sample_rate = 8000
    time = np.arange(8000) / sample_rate
    frame = np.sin(2 * np.pi * 440 * time)
    features, _ = extract_features(frame, sample_rate)
    assert features[0, 0] == pytest.approx(1 / np.sqrt(2), abs=0.02)
    assert features[0, 3] == pytest.approx(440, abs=3)


def test_features_reject_invalid_sample_rate():
    with pytest.raises(ValueError):
        extract_features(np.ones((2, 16)), 0)
