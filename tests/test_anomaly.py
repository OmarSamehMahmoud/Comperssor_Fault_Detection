import numpy as np
import pytest

from compressor_ai.anomaly import RobustBaselineDetector


def test_detector_learns_healthy_baseline_and_flags_outlier():
    rng = np.random.default_rng(7)
    healthy = rng.normal(0, 0.02, size=(100, 3))
    detector = RobustBaselineDetector(threshold=4.5).fit(healthy)
    samples = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    scores = detector.score_samples(samples)
    predictions = detector.predict(samples)
    assert scores[1] > scores[0]
    assert predictions.tolist() == [False, True]


def test_detector_requires_fit_before_scoring():
    with pytest.raises(RuntimeError):
        RobustBaselineDetector().score_samples(np.ones((1, 2)))


def test_detector_rejects_mismatched_feature_dimensions():
    detector = RobustBaselineDetector().fit(np.ones((3, 2)))
    with pytest.raises(ValueError, match="dimensions"):
        detector.score_samples(np.ones((2, 3)))
