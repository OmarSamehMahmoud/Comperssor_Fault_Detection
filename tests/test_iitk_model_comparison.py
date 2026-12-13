import numpy as np
import pytest
import soundfile as sf

from compressor_ai.iitk_audio_benchmark import CLASS_FOLDERS
from compressor_ai.iitk_model_comparison import run_iitk_model_comparison


def _make_dataset(root, per_class=6):
    sample_rate = 16_000
    sample_count = 50_000
    time = np.arange(sample_count, dtype=np.float32) / sample_rate
    for class_index, folder in enumerate(CLASS_FOLDERS):
        class_dir = root / folder
        class_dir.mkdir(parents=True)
        frequency = 130.0 + class_index * 160.0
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


def test_model_comparison_uses_one_shared_grouped_holdout(tmp_path):
    dataset = tmp_path / "AirCompressorDataset"
    _make_dataset(dataset)
    output = tmp_path / "comparison"

    report = run_iitk_model_comparison(
        dataset,
        output,
        license_id="reviewed test license",
        license_reviewed=True,
        expected_per_class=6,
        test_size=0.25,
        seed=7,
    )

    assert report["recording_count"] == 48
    assert report["split"]["train_recordings"] == 36
    assert report["split"]["test_recordings"] == 12
    assert set(report["models"]) == {
        "logmel_rbf_svm",
        "logmel_extra_trees",
        "logmel_random_forest",
    }
    assert report["ranking_by_macro_f1"][0] in report["models"]
    for result in report["models"].values():
        assert 0.0 <= result["macro_f1"] <= 1.0
        assert result["training_seconds"] >= 0.0
        assert result["single_recording_inference_ms_median"] >= 0.0
        assert result["model_size_bytes"] > 0
        assert (output / result["model_file"]).is_file()
    assert (output / "iitk_model_comparison.json").is_file()


def test_model_comparison_requires_license_review(tmp_path):
    with pytest.raises(ValueError, match="license"):
        run_iitk_model_comparison(
            tmp_path,
            tmp_path / "output",
            license_id="IITK",
            license_reviewed=False,
        )
