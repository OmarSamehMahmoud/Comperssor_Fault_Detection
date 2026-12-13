import numpy as np
import pytest

from compressor_ai.anomaly import RobustBaselineDetector


def test_detector_learns_healthy_baseline_and_flags_outlier():
    rng = np.random.default_rng(7)
    healthy = rng.normal(0, 0.02, size=(100, 3))
    detector = RobustBaselineDetector(threshold=4.5).fit(
        healthy, feature_names=("rms", "centroid", "bandwidth")
    )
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


def test_analyze_returns_unknown_abnormal_not_named_fault():
    rng = np.random.default_rng(8)
    detector = RobustBaselineDetector().fit(
        rng.normal(0, 0.02, size=(100, 2)), ("rms", "centroid")
    )
    result = detector.analyze([[1.0, 1.0]])[0]
    assert result.status == "unknown_abnormal"
    assert result.flagged_features
    assert "fault" not in result.to_dict()


def test_constant_feature_uses_finite_fallback_scale():
    detector = RobustBaselineDetector().fit(np.column_stack((np.ones(20), np.arange(20))))
    scores = detector.score_samples([[1.0, 10.0]])
    assert np.all(np.isfinite(scores))


def test_model_round_trip_preserves_predictions(tmp_path):
    rng = np.random.default_rng(9)
    detector = RobustBaselineDetector().fit(
        rng.normal(size=(50, 2)), ("rms", "spectral_centroid")
    )
    path = tmp_path / "baseline.json"
    detector.save(path)
    loaded = RobustBaselineDetector.load(path)
    assert loaded.analyze([[10.0, 10.0]]) == detector.analyze([[10.0, 10.0]])


def test_fit_rejects_bad_feature_names():
    with pytest.raises(ValueError, match="feature_names"):
        RobustBaselineDetector().fit(np.ones((5, 2)), ("only_one",))


def test_non_finite_features_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        RobustBaselineDetector().fit(np.array([[1.0, 2.0], [np.nan, 3.0]]))


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError, match="threshold"):
        RobustBaselineDetector(threshold=0)
