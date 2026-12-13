from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from compressor_ai.evaluation import evaluate_baseline
from compressor_ai.registry import attach_evaluation, list_models, register_model
from compressor_ai.training import train_healthy_baseline


def _audio(path, frequency):
    rate = 8000
    t = np.arange(rate * 2) / rate
    sf.write(path, 0.2 * np.sin(2 * np.pi * frequency * t), rate)


def _entry(path, machine, session, label):
    return {"path": path.name, "label": label, "compressor_family": "reciprocating",
            "operating_condition": "steady", "machine_id": machine, "session_id": session}


def _trained(tmp_path):
    entries = []
    for index, (machine, session, frequency) in enumerate([
        ("train-1", "train-s1", 100), ("train-1", "train-s2", 100),
        ("train-2", "train-s3", 100),
    ]):
        path = tmp_path / f"train-{index}.wav"
        _audio(path, frequency)
        entries.append(_entry(path, machine, session, "healthy"))
    manifest = tmp_path / "train.json"
    manifest.write_text(json.dumps({"recordings": entries}))
    artifact = tmp_path / "baseline.json"
    train_healthy_baseline(manifest, artifact, expected_family="reciprocating",
                           expected_operating_condition="steady")
    return artifact


def test_machine_disjoint_evaluation_and_registry(tmp_path):
    artifact = _trained(tmp_path)
    entries = []
    for index, (machine, session, label, frequency) in enumerate([
        ("hold-1", "hold-s1", "healthy", 100),
        ("hold-1", "hold-s2", "healthy", 100),
        ("hold-2", "hold-s3", "abnormal", 500),
        ("hold-2", "hold-s4", "abnormal", 600),
    ]):
        path = tmp_path / f"hold-{index}.wav"
        _audio(path, frequency)
        entries.append(_entry(path, machine, session, label))
    manifest = tmp_path / "holdout.json"
    manifest.write_text(json.dumps({"recordings": entries}))
    report_path = tmp_path / "evaluation.json"
    report = evaluate_baseline(manifest, artifact, report_path)
    assert report["split_policy"] == "strict_machine_disjoint_holdout"
    assert report["approval"] == "not_approved_manual_review_required"
    assert report["metrics"]["sensitivity"] == 1.0
    database = tmp_path / "registry.sqlite3"
    model = register_model(database, artifact)
    assert model["status"] == "research_unvalidated"
    updated = attach_evaluation(database, model["id"], report_path)
    assert updated["status"] == "eligible_for_review"
    assert len(list_models(database)) == 1


def test_evaluation_rejects_training_machine_overlap(tmp_path):
    artifact = _trained(tmp_path)
    path = tmp_path / "leak.wav"
    _audio(path, 100)
    manifest = tmp_path / "leak.json"
    manifest.write_text(json.dumps({"recordings": [
        _entry(path, "train-1", "hold-s1", "healthy"),
        _entry(path, "hold-2", "hold-s2", "abnormal"),
    ]}))
    with pytest.raises(ValueError, match="overlaps"):
        evaluate_baseline(manifest, artifact, tmp_path / "report.json")


def test_evaluation_requires_both_labels_and_holdout_machines(tmp_path):
    artifact = _trained(tmp_path)
    path1, path2 = tmp_path / "h1.wav", tmp_path / "h2.wav"
    _audio(path1, 100)
    _audio(path2, 101)
    manifest = tmp_path / "healthy-only.json"
    manifest.write_text(json.dumps({"recordings": [
        _entry(path1, "hold-1", "s1", "healthy"),
        _entry(path2, "hold-2", "s2", "healthy"),
    ]}))
    with pytest.raises(ValueError, match="both healthy and abnormal"):
        evaluate_baseline(manifest, artifact, tmp_path / "report.json")


def test_registry_rejects_report_for_another_model(tmp_path):
    artifact = _trained(tmp_path)
    database = tmp_path / "registry.sqlite3"
    model = register_model(database, artifact)
    report = {"schema": "compressor-ai-holdout-evaluation/v1",
              "model_artifact_sha256": "wrong", "status": "eligible_for_review",
              "metrics": {}, "gates": {"passed": True}}
    report_path = tmp_path / "wrong-report.json"
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="different model"):
        attach_evaluation(database, model["id"], report_path)
