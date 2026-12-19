import importlib

import numpy as np
import pytest
import soundfile as sf

from compressor_ai.iitk_audio_benchmark import CLASS_FOLDERS

torch = pytest.importorskip("torch")

cnn_module = importlib.import_module("compressor_ai.iitk_cnn_benchmark")
CompactLogMelCNN = cnn_module.CompactLogMelCNN
extract_logmel_image = cnn_module.extract_logmel_image
run_iitk_cnn_benchmark = cnn_module.run_iitk_cnn_benchmark


def _make_dataset(root, per_class=4):
    sample_rate = 16_000
    sample_count = 50_000
    time = np.arange(sample_count, dtype=np.float32) / sample_rate
    for class_index, folder in enumerate(CLASS_FOLDERS):
        class_dir = root / folder
        class_dir.mkdir(parents=True)
        frequency = 140.0 + class_index * 150.0
        for recording_index in range(per_class):
            signal = 0.3 * np.sin(
                2 * np.pi * (frequency + recording_index * 2) * time
            )
            sf.write(
                class_dir / f"recording_{recording_index:03d}.wav",
                signal,
                sample_rate,
                subtype="PCM_16",
            )


def test_logmel_image_shape_and_finiteness():
    signal = np.sin(2 * np.pi * 440 * np.arange(50_000) / 16_000)
    image = extract_logmel_image(signal)
    assert image.shape[0] == 64
    assert image.shape[1] > 1
    assert np.isfinite(image).all()


def test_compact_cnn_forward_shape():
    model = CompactLogMelCNN(class_count=8)
    output = model(torch.zeros(3, 1, 64, 192))
    assert output.shape == (3, 8)


def test_cnn_benchmark_trains_and_saves_report(tmp_path):
    dataset = tmp_path / "AirCompressorDataset"
    _make_dataset(dataset)
    output = tmp_path / "cnn"

    report = run_iitk_cnn_benchmark(
        dataset,
        output,
        license_id="reviewed test license",
        license_reviewed=True,
        expected_per_class=4,
        test_size=0.25,
        seed=7,
        epochs=1,
        batch_size=8,
    )

    assert report["recording_count"] == 32
    assert report["split"]["train_recordings"] == 24
    assert report["split"]["test_recordings"] == 8
    assert report["device"] == "cpu"
    assert 0.0 <= report["metrics"]["macro_f1"] <= 1.0
    assert report["metrics"]["model_size_bytes"] > 0
    assert (output / "iitk_logmel_cnn.pt").is_file()
    assert (output / "iitk_cnn_benchmark.json").is_file()


def test_cnn_benchmark_requires_license_review(tmp_path):
    with pytest.raises(ValueError, match="license"):
        run_iitk_cnn_benchmark(
            tmp_path,
            tmp_path / "output",
            license_id="IITK",
            license_reviewed=False,
        )
