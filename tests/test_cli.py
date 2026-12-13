import json

import numpy as np
import soundfile as sf

from compressor_ai.cli import main


def test_inspect_command_writes_report(tmp_path, monkeypatch):
    audio_root = tmp_path / "audio"
    audio_root.mkdir()
    sf.write(audio_root / "sample.wav", np.zeros(800), 8000)
    report_path = tmp_path / "report.json"
    monkeypatch.setattr(
        "sys.argv",
        ["compressor-dataset", "inspect", str(audio_root), "--output", str(report_path)],
    )

    main()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["audio_files_read"] == 1


def test_split_command_writes_machine_grouped_manifest(tmp_path, monkeypatch):
    records = []
    for index in range(3):
        records.append(
            {
                "sample_id": f"sample-{index}",
                "relative_path": f"audio/sample-{index}.wav",
                "dataset_id": "demo",
                "compressor_family": "reciprocating",
                "machine_id": f"machine-{index}",
                "session_id": f"session-{index}",
                "condition": "healthy",
                "source": "test fixture",
                "license": "CC0-1.0",
            }
        )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(records), encoding="utf-8")
    output_path = tmp_path / "split.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "compressor-dataset",
            "split",
            str(manifest_path),
            "--output",
            str(output_path),
            "--seed",
            "9",
        ],
    )

    main()

    split_records = json.loads(output_path.read_text(encoding="utf-8"))
    assert {record["split"] for record in split_records} == {
        "train",
        "validation",
        "test",
    }


def test_validate_command_accepts_known_family_and_verified_license(tmp_path, monkeypatch, capsys):
    records = [{
        "sample_id": "sample-001",
        "relative_path": "audio/sample.wav",
        "dataset_id": "fixture",
        "compressor_family": "rotary_screw",
        "machine_id": "machine-001",
        "session_id": "session-001",
        "condition": "healthy",
        "source": "test fixture",
        "license": "CC0-1.0",
    }]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(records), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv", ["compressor-dataset", "validate", str(manifest_path)]
    )

    main()

    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "valid"
    assert report["records"] == 1
    assert report["families"] == ["rotary_screw"]


def test_validate_command_rejects_unknown_family(tmp_path, monkeypatch):
    records = [{
        "sample_id": "sample-002",
        "relative_path": "audio/sample.wav",
        "dataset_id": "fixture",
        "compressor_family": "unknown_magic_machine",
        "machine_id": "machine-002",
        "session_id": "session-002",
        "condition": "healthy",
        "source": "test fixture",
        "license": "CC0-1.0",
    }]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(records), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv", ["compressor-dataset", "validate", str(manifest_path)]
    )

    try:
        main()
    except SystemExit as exc:
        assert "unknown compressor_family" in str(exc)
    else:
        raise AssertionError("Expected unknown compressor family to be rejected")
