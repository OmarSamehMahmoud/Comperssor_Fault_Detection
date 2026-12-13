import numpy as np
import pytest
import soundfile as sf

from compressor_ai.iitk_import import build_iitk_manifest


def make_iitk_tree(root, *, sample_rate=16_000, frames=50_000):
    folders = ("Healthy", "LIV", "LOV", "NRV", "Piston", "Flywheel", "Riderbelt", "Bearing")
    for index, folder in enumerate(folders):
        target = root / folder
        target.mkdir(parents=True)
        sf.write(
            target / f"preprocess_Reading{index + 1}.wav",
            np.zeros(frames),
            sample_rate,
        )


def test_iitk_import_requires_explicit_license_review(tmp_path):
    make_iitk_tree(tmp_path)
    with pytest.raises(ValueError, match="license.txt"):
        build_iitk_manifest(tmp_path, license_id="CC-BY-4.0")


def test_iitk_import_builds_eight_state_mono_manifest(tmp_path):
    make_iitk_tree(tmp_path)
    records = build_iitk_manifest(
        tmp_path,
        license_id="RESEARCH-ONLY-TEST-LICENSE",
        license_reviewed=True,
        expected_per_class=1,
    )
    assert len(records) == 8
    assert {record["compressor_family"] for record in records} == {"reciprocating"}
    assert {record["machine_id"] for record in records} == {
        "iitk-single-reciprocating-machine-001"
    }
    assert sum(record["condition"] == "healthy" for record in records) == 1
    assert sum(record["condition"] == "fault" for record in records) == 7
    assert all(record["sample_rate"] == 16_000 for record in records)
    assert all(record["sample_rate_is_unverified"] for record in records)
    assert all(
        "resolve this discrepancy" in record["sample_rate_note"] for record in records
    )
    assert all(record["channels"] == 1 for record in records)
    assert all(len(record["sha256"]) == 64 for record in records)


def test_iitk_import_rejects_wrong_audio_format(tmp_path):
    make_iitk_tree(tmp_path)
    sf.write(tmp_path / "Healthy" / "bad_rate.wav", np.zeros(24_000), 8_000)
    with pytest.raises(ValueError, match="unsupported audio signature"):
        build_iitk_manifest(
            tmp_path,
            license_id="TEST-LICENSE",
            license_reviewed=True,
            expected_per_class=2,
        )


def test_iitk_import_rejects_unreviewed_or_placeholder_license(tmp_path):
    make_iitk_tree(tmp_path)
    with pytest.raises(ValueError, match="exact reviewed license"):
        build_iitk_manifest(
            tmp_path,
            license_id="REPLACE_WITH_LICENSE",
            license_reviewed=True,
            expected_per_class=1,
        )



def test_iitk_import_accepts_original_50khz_release(tmp_path):
    make_iitk_tree(tmp_path, sample_rate=50_000, frames=250_000)
    records = build_iitk_manifest(
        tmp_path,
        license_id="TEST-LICENSE",
        license_reviewed=True,
        expected_per_class=1,
    )
    assert len(records) == 8
    assert all(record["sample_rate"] == 50_000 for record in records)
    assert all(not record["sample_rate_is_unverified"] for record in records)
    assert all(record["sample_rate_note"] is None for record in records)
    assert all(record["duration_seconds"] == pytest.approx(5.0) for record in records)
