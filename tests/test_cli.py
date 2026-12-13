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
