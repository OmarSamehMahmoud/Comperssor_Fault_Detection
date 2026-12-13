"""Train and evaluate a DCASE-shaped log-mel autoencoder on AirCompressor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from dcase_air_compressor import (
    LICENSE,
    TEST_MD5,
    TEST_URL,
    TRAIN_MD5,
    TRAIN_URL,
    classification_metrics,
    download_ground_truth,
    download_verified,
    find_audio_dir,
    read_ground_truth,
    roc_auc,
    safe_extract,
)

from compressor_ai.dcase_autoencoder import (
    AETrainingConfig,
    N_MELS,
    _torch_components,
    context_windows,
    fit_model_residual_precision,
    log_mel_frames,
    reconstruction_score,
    selective_mahalanobis_recording_score,
    train_autoencoder,
    windows_from_recordings,
)


def recording_windows(path: Path) -> np.ndarray:
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return context_windows(log_mel_frames(np.mean(samples, axis=1), sample_rate))


def score_recording(path: Path, model: Any) -> float:
    return reconstruction_score(model, recording_windows(path))


def score_recording_mahalanobis(
    path: Path,
    model: Any,
    source_precision: np.ndarray,
    target_precision: np.ndarray,
) -> float:
    return selective_mahalanobis_recording_score(
        model, recording_windows(path), source_precision, target_precision
    )


def run_autoencoder(
    train_dir: Path,
    test_dir: Path,
    ground_truth_path: Path,
    output_dir: Path,
    config: AETrainingConfig,
) -> dict[str, Any]:
    train_files = sorted(train_dir.rglob("*.wav"))
    test_by_name = {path.name: path for path in test_dir.rglob("*.wav")}
    labels_by_name = read_ground_truth(ground_truth_path)
    if len(train_files) != 1000 or len(test_by_name) != 200:
        raise ValueError(
            f"Expected 1000 training and 200 test clips; got {len(train_files)} "
            f"and {len(test_by_name)}"
        )
    if set(test_by_name) != set(labels_by_name):
        raise ValueError("Evaluation WAV filenames do not exactly match official labels")
    if any("_normal_" not in path.stem.casefold() for path in train_files):
        raise ValueError("Autoencoder training must use normal recordings only")

    training_windows, domain_windows = windows_from_recordings(
        train_files, config.max_windows_per_recording
    )
    model, training = train_autoencoder(training_windows, config)
    training_scores = [score_recording(path, model) for path in train_files]
    threshold = float(np.quantile(training_scores, 0.95))

    source_windows = domain_windows["source"]
    target_windows = domain_windows["target"]
    if len(source_windows) < 2:
        raise ValueError("Selective Mahalanobis requires source-domain training windows")
    if len(target_windows) < 2:
        target_windows = source_windows
    source_precision = fit_model_residual_precision(model, source_windows)
    target_precision = fit_model_residual_precision(model, target_windows)
    training_mahalanobis_scores = [
        score_recording_mahalanobis(
            path, model, source_precision, target_precision
        )
        for path in train_files
    ]
    mahalanobis_threshold = float(
        np.quantile(training_mahalanobis_scores, 0.95)
    )

    test_files = [test_by_name[name] for name in sorted(labels_by_name)]
    labels = [labels_by_name[path.name] for path in test_files]
    scores = [score_recording(path, model) for path in test_files]
    predictions = [int(score >= threshold) for score in scores]
    mahalanobis_scores = [
        score_recording_mahalanobis(
            path, model, source_precision, target_precision
        )
        for path in test_files
    ]
    mahalanobis_predictions = [
        int(score >= mahalanobis_threshold) for score in mahalanobis_scores
    ]

    metrics = {
        "roc_auc": roc_auc(labels, scores),
        **classification_metrics(labels, predictions),
    }
    mahalanobis_metrics = {
        "roc_auc": roc_auc(labels, mahalanobis_scores),
        **classification_metrics(labels, mahalanobis_predictions),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    torch, _, _ = _torch_components()
    torch.save(model.state_dict(), output_dir / "dcase_logmel_autoencoder.pt")
    np.savez_compressed(
        output_dir / "dcase_logmel_mahalanobis_precision.npz",
        source_precision=source_precision,
        target_precision=target_precision,
    )
    report: dict[str, Any] = {
        "schema": "compressor-ai-dcase-logmel-ae/v1",
        "status": "research_unvalidated",
        "method": (
            "DCASE-shaped log-mel MLP autoencoder with Simple MSE and "
            "Selective Mahalanobis scoring"
        ),
        "dataset": {
            "name": "DCASE 2024 Task 2 AirCompressor",
            "license": LICENSE,
            "training_recordings": len(train_files),
            "test_recordings": len(test_files),
            "training_archive_md5": TRAIN_MD5,
            "test_archive_md5": TEST_MD5,
        },
        "protocol": {
            "training_labels": "normal_only",
            "evaluation_labels_used_for_training_or_threshold": False,
            "split_unit": "original_recording",
            "threshold": "95th percentile of training-normal recording scores",
            "aggregation": "mean reconstruction MSE over five-frame log-mel windows",
            "sample_rate_hz": 16000,
            "n_mels": 128,
            "context_frames": 5,
            "input_dimensions": 640,
            "source_training_windows": len(domain_windows["source"]),
            "target_training_windows": len(domain_windows["target"]),
        },
        "training": training,
        "threshold": threshold,
        "metrics": metrics,
        "selective_mahalanobis": {
            "threshold": mahalanobis_threshold,
            "metrics": mahalanobis_metrics,
            "covariance_dimensions": N_MELS,
            "covariance_domains": ["source", "target"],
            "score_rule": (
                "minimum of source-precision and target-precision "
                "recording-level mean residual distances"
            ),
            "ridge": 1e-4,
        },
        "per_recording": [
            {
                "file": path.name,
                "label": "anomaly" if label else "normal",
                "score": score,
                "prediction": "anomaly_candidate" if prediction else "within_baseline",
                "selective_mahalanobis_score": mahalanobis_score,
                "selective_mahalanobis_prediction": (
                    "anomaly_candidate"
                    if mahalanobis_prediction
                    else "within_baseline"
                ),
            }
            for (
                path,
                label,
                score,
                prediction,
                mahalanobis_score,
                mahalanobis_prediction,
            ) in zip(
                test_files,
                labels,
                scores,
                predictions,
                mahalanobis_scores,
                mahalanobis_predictions,
                strict=True,
            )
        ],
        "limitations": [
            "Independent implementation inspired by the published DCASE AE recipe, not a verbatim official baseline port.",
            "One DCASE AirCompressor use case only; no universal compressor-family claim.",
            "Anomaly screening only; no named mechanical fault classification.",
            "No machine-disjoint or field-validation claim.",
            "Threshold is calibrated on training-normal recordings, not the evaluation labels.",
        ],
    }
    (output_dir / "dcase_logmel_autoencoder_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/dcase2024"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/dcase2024"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-windows-per-recording", type=int, default=128)
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    if args.download:
        archives = data_root / "archives"
        train_zip = archives / "eval_data_AirCompressor_train.zip"
        test_zip = archives / "eval_data_AirCompressor_test.zip"
        download_verified(TRAIN_URL, train_zip, TRAIN_MD5)
        download_verified(TEST_URL, test_zip, TEST_MD5)
        safe_extract(train_zip, data_root / "train_extract")
        safe_extract(test_zip, data_root / "test_extract")
    ground_truth = (
        data_root / "ground_truth" / "ground_truth_AirCompressor_section_00_test.csv"
    )
    if args.download or not ground_truth.is_file():
        download_ground_truth(ground_truth)
    config = AETrainingConfig(
        epochs=args.epochs,
        max_windows_per_recording=args.max_windows_per_recording,
    )
    report = run_autoencoder(
        find_audio_dir(data_root / "train_extract", "train"),
        find_audio_dir(data_root / "test_extract", "test"),
        ground_truth,
        args.output_dir.resolve(),
        config,
    )
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
