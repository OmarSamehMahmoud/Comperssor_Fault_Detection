from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from compressor_ai.training import (
    load_baseline_artifact,
    score_audio,
    train_healthy_baseline,
)


def write_audio(path, frequency):
    rate = 8000
    t = np.arange(rate * 2) / rate
    sf.write(path, 0.2 * np.sin(2 * np.pi * frequency * t), rate)

def build_manifest(tmp_path, entries):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"recordings": entries}), encoding="utf-8")
    return path

def entry(path, machine, session, label="healthy", family="reciprocating", **context):
    return {"path": path.name, "label": label, "compressor_family": family,
            "operating_condition": "steady", "machine_id": machine, "session_id": session,
            **context}

def test_train_roundtrip_and_score_is_research_only(tmp_path):
    entries = []
    for i, (machine, session, freq) in enumerate([("m1","s1",100),("m1","s2",101),("m2","s3",99)]):
        audio = tmp_path / f"healthy_{i}.wav"; write_audio(audio, freq)
        entries.append(entry(audio, machine, session))
    manifest = build_manifest(tmp_path, entries); artifact_path = tmp_path / "models" / "baseline.json"
    artifact = train_healthy_baseline(manifest, artifact_path, expected_family="reciprocating",
                                      expected_operating_condition="steady")
    assert artifact["status"] == "research_unvalidated"
    assert artifact["evaluation"]["status"] == "not_evaluated"
    assert artifact["distinct_machine_count"] == 2
    assert load_baseline_artifact(artifact_path)["artifact_sha256"]
    result = score_audio(tmp_path / "healthy_0.wav", artifact_path)
    assert result["status"] == "research_unvalidated"
    assert "fault_diagnosis" not in result

def test_rejects_non_healthy_data(tmp_path):
    audio = tmp_path / "sample.wav"; write_audio(audio, 100)
    manifest = build_manifest(tmp_path, [entry(audio,"m1","s1","faulty"), entry(audio,"m2","s2","faulty")])
    with pytest.raises(ValueError, match="healthy"):
        train_healthy_baseline(manifest, tmp_path / "out.json", expected_family="reciprocating",
                               expected_operating_condition="steady")

def test_requires_multiple_machines(tmp_path):
    entries = []
    for i in range(3):
        audio = tmp_path / f"{i}.wav"; write_audio(audio, 100+i)
        entries.append(entry(audio, "same-machine", f"s{i}"))
    manifest = build_manifest(tmp_path, entries)
    with pytest.raises(ValueError, match="two machines"):
        train_healthy_baseline(manifest, tmp_path / "model.json", expected_family="reciprocating",
                               expected_operating_condition="steady")

def test_artifact_tampering_is_detected(tmp_path):
    entries = []
    for i, machine in enumerate(["m1","m2","m2"]):
        audio = tmp_path / f"{i}.wav"; write_audio(audio, 100+i)
        entries.append(entry(audio, machine, f"s{i}"))
    manifest = build_manifest(tmp_path, entries); artifact = tmp_path / "model.json"
    train_healthy_baseline(manifest, artifact, expected_family="reciprocating",
                           expected_operating_condition="steady")
    data = json.loads(artifact.read_text()); data["threshold"] = 0.1
    artifact.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="integrity"):
        load_baseline_artifact(artifact)



def test_score_reports_frame_level_persistence_without_fault_diagnosis(tmp_path):
    entries = []
    for i, (machine, session, freq) in enumerate(
        [("m1", "s1", 100), ("m1", "s2", 101), ("m2", "s3", 99)]
    ):
        audio = tmp_path / f"healthy_{i}.wav"
        write_audio(audio, freq)
        entries.append(entry(audio, machine, session))
    manifest = build_manifest(tmp_path, entries)
    artifact = tmp_path / "baseline.json"
    train_healthy_baseline(
        manifest, artifact, expected_family="reciprocating",
        expected_operating_condition="steady",
    )

    result = score_audio(tmp_path / "healthy_0.wav", artifact)
    summary = result["frame_summary"]
    assert summary["frame_count"] >= 1
    assert 0 <= summary["flagged_frame_count"] <= summary["frame_count"]
    assert 0.0 <= summary["flagged_frame_ratio"] <= 1.0
    assert summary["longest_consecutive_flagged_frames"] <= summary["frame_count"]
    assert len(summary["flagged_frame_indices"]) == summary["flagged_frame_count"]
    assert "fault_diagnosis" not in result


def test_signature_comparison_requires_complete_matching_context(tmp_path):
    entries = []
    for i, (machine, session, frequency) in enumerate(
        [("m1", "s1", 100), ("m1", "s2", 101), ("m2", "s3", 99)]
    ):
        audio = tmp_path / f"context_{i}.wav"
        write_audio(audio, frequency)
        entries.append(entry(audio, machine, session, microphone_type="USB measurement mic",
            microphone_position="compressor_body", microphone_distance_m=0.30,
            rpm=1800+i*10, load_percent=60+i*2))
    manifest = build_manifest(tmp_path, entries)
    artifact = tmp_path / "context-baseline.json"
    train_healthy_baseline(manifest, artifact, expected_family="reciprocating",
        expected_operating_condition="steady")
    incomplete = score_audio(tmp_path / "context_0.wav", artifact)
    assert incomplete["signature_comparison"]["status"] == "insufficient_live_context"
    assert not incomplete["signature_comparison"]["comparable"]
    matched = score_audio(tmp_path / "context_0.wav", artifact, context={
        "sample_rate_hz":8000,"microphone_type":"USB measurement mic",
        "microphone_position":"compressor_body","microphone_distance_m":0.30,
        "rpm":1810,"load_percent":62})
    assert matched["signature_comparison"]["comparable"] is True
    assert matched["signature_comparison"]["status"] in {
        "within_reference_envelope","outside_reference_envelope"}
    assert len(matched["signature_comparison"]["feature_comparisons"]) == 5
    mismatch = score_audio(tmp_path / "context_0.wav", artifact, context={
        "sample_rate_hz":8000,"microphone_type":"phone microphone",
        "microphone_position":"compressor_body","microphone_distance_m":0.30,
        "rpm":1810,"load_percent":62})
    assert mismatch["signature_comparison"]["status"] == "context_mismatch"
    assert mismatch["signature_comparison"]["mismatched_fields"] == ["microphone_type"]
