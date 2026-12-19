import io
import wave
import zipfile

import pytest

from compressor_ai.iitk_archive_audit import EXPECTED_CLASSES, audit_iitk_archive


def wav_bytes(rate=16000, frames=50000, channels=1, sample_width=2):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sample_width)
        wav.setframerate(rate)
        wav.writeframes(b"\x00" * frames * channels * sample_width)
    return buffer.getvalue()


def make_archive(path, *, per_class=2, license_text="Redistribution terms"):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("AirCompressorDataset/license.txt", license_text)
        for label in sorted(EXPECTED_CLASSES):
            for index in range(per_class):
                name = f"AirCompressorDataset/{label}/sample_{index}.wav"
                archive.writestr(name, wav_bytes())


def test_audit_reports_all_classes_and_wav_metadata(tmp_path):
    archive = tmp_path / "iitk.zip"
    make_archive(archive)

    report = audit_iitk_archive(archive, expected_per_class=2)

    assert report["wav_count"] == 16
    assert report["class_counts"] == {label: 2 for label in sorted(EXPECTED_CLASSES)}
    assert report["audio_metadata_counts"] == [{
        "sample_rate_hz": 16000,
        "channels": 1,
        "frames": 50000,
        "sample_width_bytes": 2,
        "files": 16,
        "duration_seconds": 3.125,
    }]
    assert report["license_text"] == "Redistribution terms"
    assert report["ready_for_training"] is True


def test_audit_fails_when_license_missing(tmp_path):
    archive = tmp_path / "no-license.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("Healthy/sample.wav", wav_bytes())
    with pytest.raises(ValueError, match="license.txt"):
        audit_iitk_archive(archive)


def test_audit_marks_wrong_class_counts_not_ready(tmp_path):
    archive = tmp_path / "partial.zip"
    make_archive(archive, per_class=1)
    report = audit_iitk_archive(archive, expected_per_class=2)
    assert report["ready_for_training"] is False
    assert len(report["wrong_class_counts"]) == 8
