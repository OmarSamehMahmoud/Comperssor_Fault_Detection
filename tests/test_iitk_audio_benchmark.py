import shutil

import numpy as np
import pytest
import soundfile as sf

from compressor_ai.iitk_audio_benchmark import (
    CLASS_FOLDERS,
    extract_logmel_summary,
    run_iitk_audio_benchmark,
)


def make_audio_dataset(root, *, per_class=6):
    sample_rate = 16_000
    sample_count = 50_000
    time = np.arange(sample_count, dtype=np.float32) / sample_rate
    for class_index, folder in enumerate(CLASS_FOLDERS):
        class_dir = root / folder
        class_dir.mkdir(parents=True)
        frequency = 120.0 + class_index * 170.0
        for recording_index in range(per_class):
            signal = 0.35 * np.sin(
                2 * np.pi * (frequency + recording_index) * time
            )
            sf.write(
                class_dir / f"recording_{recording_index:03d}.wav",
                signal,
                sample_rate,
                subtype="PCM_16",
            )


def test_logmel_summary_has_expected_fixed_dimension():
    signal = np.sin(2 * np.pi * 440 * np.arange(50_000) / 16_000)
    features = extract_logmel_summary(signal, 16_000)
    assert features.shape == (256,)
    assert np.isfinite(features).all()


def test_iitk_audio_benchmark_trains_and_reports_holdout(tmp_path):
    dataset = tmp_path / "AirCompressorDataset"
    make_audio_dataset(dataset)
    output = tmp_path / "artifacts"

    report = run_iitk_audio_benchmark(
        dataset,
        output,
        license_id="IITK archive BSD-2-Clause-style license",
        license_reviewed=True,
        expected_per_class=6,
        test_size=0.25,
        seed=7,
    )

    assert report["recording_count"] == 48
    assert report["feature_dimension"] == 256
    assert report["split"]["train_recordings"] == 36
    assert report["split"]["test_recordings"] == 12
    assert set(report["class_counts"].values()) == {6}
    assert report["status"] == "exploratory_within_machine_only"
    assert (output / "iitk_logmel_svc.joblib").is_file()
    assert (output / "iitk_audio_benchmark.json").is_file()
    assert len(report["metrics"]["confusion_matrix"]) == 8


def test_iitk_audio_benchmark_requires_license_review(tmp_path):
    dataset = tmp_path / "AirCompressorDataset"
    dataset.mkdir()
    with pytest.raises(ValueError, match="license"):
        run_iitk_audio_benchmark(
            dataset,
            tmp_path / "artifacts",
            license_id="IITK",
            license_reviewed=False,
        )



def test_exact_duplicate_recordings_are_kept_in_one_split(tmp_path):
    dataset = tmp_path / "AirCompressorDataset"
    make_audio_dataset(dataset, per_class=10)
    duplicate = dataset / "Healthy" / "recording_duplicate.wav"
    shutil.copyfile(dataset / "Healthy" / "recording_000.wav", duplicate)

    report = run_iitk_audio_benchmark(
        dataset,
        tmp_path / "artifacts",
        license_id="IITK archive BSD-2-Clause-style license",
        license_reviewed=True,
        expected_per_class=None,
        test_size=0.20,
        seed=19,
    )

    assert report["recording_count"] == 81
    assert report["split"]["duplicate_recordings"] == 1
    assert report["split"]["train_unique_content_groups"] + report["split"]["test_unique_content_groups"] == 80
