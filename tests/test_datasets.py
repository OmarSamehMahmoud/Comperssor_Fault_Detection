import json

import numpy as np
import pytest
import soundfile as sf

from compressor_ai.datasets import (
    assign_group_splits,
    inspect_audio,
    inspect_dataset,
    load_manifest,
    save_manifest,
    sha256_file,
    validate_record,
)


def make_record(sample_id="sample-1", machine_id="machine-1", **overrides):
    record = {
        "sample_id": sample_id,
        "relative_path": f"audio/{sample_id}.wav",
        "dataset_id": "demo-dataset",
        "compressor_family": "reciprocating",
        "machine_id": machine_id,
        "session_id": f"session-{machine_id}",
        "condition": "healthy",
        "source": "locally recorded",
        "license": "CC0-1.0",
    }
    record.update(overrides)
    return record


def test_sha256_file_is_stable(tmp_path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"compressor-audio")
    assert sha256_file(path) == sha256_file(path)
    assert len(sha256_file(path)) == 64


def test_inspect_audio_reads_metadata(tmp_path):
    path = tmp_path / "tone.wav"
    sf.write(path, np.zeros(1600), 16000)
    metadata = inspect_audio(path)
    assert metadata["sample_rate"] == 16000
    assert metadata["frames"] == 1600
    assert metadata["channels"] == 1
    assert metadata["duration_seconds"] == pytest.approx(0.1)


def test_validate_record_requires_fault_label():
    with pytest.raises(ValueError, match="fault_label"):
        validate_record(make_record(condition="fault"))


@pytest.mark.parametrize("relative_path", ["../outside.wav", "/absolute.wav"])
def test_validate_record_rejects_escaping_paths(relative_path):
    with pytest.raises(ValueError, match="relative_path"):
        validate_record(make_record(relative_path=relative_path))


def test_validate_record_rejects_unknown_condition():
    with pytest.raises(ValueError, match="condition"):
        validate_record(make_record(condition="maybe"))


def test_manifest_round_trip_and_duplicate_detection(tmp_path):
    path = tmp_path / "manifest.json"
    records = [make_record()]
    save_manifest(records, path)
    assert load_manifest(path) == records

    duplicate_path = tmp_path / "duplicate.json"
    duplicate_path.write_text(json.dumps(records * 2), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(duplicate_path)


def test_inspect_dataset_reports_audio_and_errors(tmp_path):
    sf.write(tmp_path / "valid.wav", np.zeros(800), 8000)
    (tmp_path / "broken.wav").write_bytes(b"not audio")
    report = inspect_dataset(tmp_path)
    assert report["audio_files_found"] == 2
    assert report["audio_files_read"] == 1
    assert len(report["errors"]) == 1
    assert report["sample_rate_counts"] == {8000: 1}


def test_assign_group_splits_keeps_machine_groups_together():
    records = [
        make_record("a1", "machine-a"),
        make_record("a2", "machine-a"),
        make_record("b1", "machine-b"),
        make_record("c1", "machine-c"),
        make_record("d1", "machine-d"),
    ]
    first = assign_group_splits(records, seed=7)
    second = assign_group_splits(records, seed=7)
    assert first == second
    by_machine = {}
    for record in first:
        by_machine.setdefault(record["machine_id"], set()).add(record["split"])
    assert all(len(splits) == 1 for splits in by_machine.values())
    assert {record["split"] for record in first} == {"train", "validation", "test"}


def test_assign_group_splits_rejects_too_few_machines():
    with pytest.raises(ValueError, match="three distinct"):
        assign_group_splits(
            [make_record("a", "machine-a"), make_record("b", "machine-b")]
        )


def test_assign_group_splits_rejects_bad_ratios():
    records = [make_record(str(i), f"machine-{i}") for i in range(3)]
    with pytest.raises(ValueError, match="sum to 1"):
        assign_group_splits(records, ratios={"train": 0.8, "validation": 0.1, "test": 0.2})



def test_load_manifest_can_verify_file_and_checksum(tmp_path):
    audio_root = tmp_path / "audio"
    audio_root.mkdir()
    audio_path = audio_root / "sample-1.wav"
    sf.write(audio_path, np.zeros(400), 8000)
    record = make_record(sha256=sha256_file(audio_path))
    manifest_path = tmp_path / "manifest.json"
    save_manifest([record], manifest_path)

    loaded = load_manifest(manifest_path, dataset_root=tmp_path, verify_files=True)
    assert loaded[0]["sha256"] == record["sha256"]


def test_load_manifest_rejects_checksum_mismatch(tmp_path):
    audio_root = tmp_path / "audio"
    audio_root.mkdir()
    sf.write(audio_root / "sample-1.wav", np.zeros(400), 8000)
    record = make_record(sha256="0" * 64)
    manifest_path = tmp_path / "manifest.json"
    save_manifest([record], manifest_path)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_manifest(manifest_path, dataset_root=tmp_path, verify_files=True)


def test_load_manifest_requires_root_when_verifying_files(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    save_manifest([make_record()], manifest_path)

    with pytest.raises(ValueError, match="dataset_root is required"):
        load_manifest(manifest_path, verify_files=True)
