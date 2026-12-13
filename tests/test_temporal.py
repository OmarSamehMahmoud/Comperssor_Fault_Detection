from compressor_ai.temporal import summarize_temporal_samples


def _sample(sequence: int, score: float, flagged: bool, rpm: float | None = 1800.0):
    return {
        "sequence": sequence,
        "rpm": rpm,
        "load_percent": 65.0,
        "decision": {
            "max_deviation_score": score,
            "threshold": 4.5,
            "anomaly_candidate": flagged,
        },
    }


def test_temporal_summary_does_not_escalate_single_spike():
    result = summarize_temporal_samples([
        _sample(1, 1.0, False), _sample(2, 5.2, True),
        _sample(3, 1.1, False), _sample(4, 1.2, False),
    ])
    assert result["state"] == "isolated_or_intermittent_deviation"
    assert result["flagged_chunks"] == 1
    assert result["consecutive_flagged_chunks"] == 0


def test_temporal_summary_identifies_persistent_deviation_candidate():
    result = summarize_temporal_samples([
        _sample(1, 5.0, True), _sample(2, 5.4, True),
        _sample(3, 5.8, True), _sample(4, 6.0, True),
    ])
    assert result["state"] == "persistent_deviation_candidate"
    assert result["consecutive_flagged_chunks"] == 4
    assert result["flagged_chunk_ratio"] == 1.0


def test_temporal_summary_identifies_gradual_drift_without_fault_name():
    result = summarize_temporal_samples([
        _sample(1, 1.0, False), _sample(2, 1.8, False),
        _sample(3, 2.8, False), _sample(4, 3.8, False),
    ])
    assert result["state"] == "gradual_drift_candidate"
    assert "fault" not in result["state"]


def test_temporal_summary_preserves_operating_metadata():
    result = summarize_temporal_samples([
        _sample(1, 1.0, False, 1750), _sample(2, 1.1, False, 1800),
        _sample(3, 1.2, False, 1850),
    ])
    assert result["rpm_samples"] == [1750, 1800, 1850]
    assert result["load_percent_samples"] == [65.0, 65.0, 65.0]


def test_temporal_summary_flags_changed_operating_context():
    samples = [
        _sample(1, 1.0, False, 1600),
        _sample(2, 1.2, False, 1700),
        _sample(3, 1.1, False, 1800),
    ]
    samples[0]["load_percent"] = 40.0
    samples[1]["load_percent"] = 55.0
    samples[2]["load_percent"] = 70.0
    result = summarize_temporal_samples(samples)
    assert result["operating_context_status"] == "changed_during_window"
    assert result["rpm_spread_percent"] > 5
    assert result["load_spread_points"] == 30.0


def test_temporal_summary_marks_missing_operating_context_incomplete():
    result = summarize_temporal_samples([
        _sample(1, 1.0, False, None),
        _sample(2, 1.1, False, None),
        _sample(3, 1.2, False, None),
    ])
    assert result["operating_context_status"] == "incomplete"


def test_temporal_state_is_context_confounded_when_rpm_load_change_with_flags():
    samples = [
        _sample(1, 5.0, True, 1500),
        _sample(2, 5.5, True, 1700),
        _sample(3, 6.0, True, 1900),
    ]
    samples[0]["load_percent"] = 35.0
    samples[1]["load_percent"] = 55.0
    samples[2]["load_percent"] = 75.0
    result = summarize_temporal_samples(samples)
    assert result["state"] == "operating_context_changed_review"
    assert result["operating_context_status"] == "changed_during_window"
