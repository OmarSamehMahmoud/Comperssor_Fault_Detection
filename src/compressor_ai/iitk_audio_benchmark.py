"""Supervised 8-state IITK compressor audio baseline using Log-Mel statistics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import soundfile as sf
from scipy.signal import stft
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CLASS_FOLDERS = {
    "Healthy": "healthy",
    "LIV": "leaking_inlet_valve",
    "LOV": "leaking_outlet_valve",
    "NRV": "non_return_valve",
    "Piston": "piston_ring",
    "Flywheel": "flywheel",
    "Riderbelt": "rider_belt",
    "Bearing": "bearing",
}
SAMPLE_RATE = 16_000
SAMPLE_COUNT = 50_000
N_FFT = 1024
HOP_LENGTH = 256
MEL_BANDS = 64


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hz_to_mel(value: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(value) / 700.0)


def _mel_filterbank(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    frequencies = np.fft.rfftfreq(N_FFT, d=1.0 / sample_rate)
    mel_points = np.linspace(
        _hz_to_mel(0.0), _hz_to_mel(sample_rate / 2.0), MEL_BANDS + 2
    )
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    filters = np.zeros((MEL_BANDS, frequencies.size), dtype=np.float64)
    for index in range(MEL_BANDS):
        left, center, right = hz_points[index : index + 3]
        rising = (frequencies - left) / max(center - left, 1e-12)
        falling = (right - frequencies) / max(right - center, 1e-12)
        filters[index] = np.maximum(0.0, np.minimum(rising, falling))
    return filters


def extract_logmel_summary(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Extract a fixed 256-value summary from one mono recording."""
    signal = np.asarray(samples, dtype=np.float32).reshape(-1)
    if signal.size < N_FFT or sample_rate <= 0:
        raise ValueError("audio must contain at least one FFT frame and a valid sample rate")
    _, _, spectrum = stft(
        signal,
        fs=sample_rate,
        window="hann",
        nperseg=N_FFT,
        noverlap=N_FFT - HOP_LENGTH,
        nfft=N_FFT,
        boundary=None,
        padded=False,
    )
    power = np.square(np.abs(spectrum), dtype=np.float64)
    mel_power = _mel_filterbank(sample_rate) @ power
    log_mel = np.log10(np.maximum(mel_power, 1e-12))
    summary = np.concatenate(
        [
            np.mean(log_mel, axis=1),
            np.std(log_mel, axis=1),
            np.quantile(log_mel, 0.10, axis=1),
            np.quantile(log_mel, 0.90, axis=1),
        ]
    )
    return summary.astype(np.float32)


def run_iitk_audio_benchmark(
    dataset_root: str | Path,
    output_dir: str | Path,
    *,
    license_id: str,
    license_reviewed: bool = False,
    expected_per_class: int | None = 225,
    test_size: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """Train and evaluate an exploratory recording-level 8-class baseline."""
    if not license_reviewed:
        raise ValueError("Review the official archive license before training")
    if not str(license_id).strip():
        raise ValueError("license_id must identify the reviewed archive license")
    if not 0.1 <= test_size <= 0.4:
        raise ValueError("test_size must be between 0.1 and 0.4")
    root = Path(dataset_root)
    if not root.is_dir():
        raise NotADirectoryError(root)

    features: list[np.ndarray] = []
    labels: list[str] = []
    file_records: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    for folder, label in CLASS_FOLDERS.items():
        class_dir = root / folder
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing IITK class folder: {folder}")
        files = sorted(path for path in class_dir.rglob("*.wav") if path.is_file())
        counts[label] = len(files)
        if not files:
            raise ValueError(f"No WAV recordings found in {folder}")
        if expected_per_class is not None and len(files) != expected_per_class:
            raise ValueError(
                f"{folder}: expected {expected_per_class} WAV files, found {len(files)}"
            )
        for path in files:
            audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
            if audio.shape[1] != 1:
                raise ValueError(f"{path}: expected mono audio, got {audio.shape[1]} channels")
            if sample_rate != SAMPLE_RATE or audio.shape[0] != SAMPLE_COUNT:
                raise ValueError(
                    f"{path}: expected {SAMPLE_RATE} Hz / {SAMPLE_COUNT} frames, "
                    f"got {sample_rate} Hz / {audio.shape[0]} frames"
                )
            features.append(extract_logmel_summary(audio[:, 0], sample_rate))
            labels.append(label)
            file_records.append(
                {
                    "relative_path": path.relative_to(root).as_posix(),
                    "sha256": _sha256(path),
                    "label": label,
                }
            )

    x = np.vstack(features)
    y = np.asarray(labels)
    groups = np.asarray([record["sha256"] for record in file_records])
    classes = sorted(set(labels))
    group_labels: dict[str, set[str]] = {}
    for group, label in zip(groups, y, strict=True):
        group_labels.setdefault(str(group), set()).add(str(label))
    conflicting_groups = {
        group: sorted(group_group_labels)
        for group, group_group_labels in group_labels.items()
        if len(group_group_labels) > 1
    }
    if conflicting_groups:
        raise ValueError(
            "Identical WAV content appears under conflicting labels: "
            f"{len(conflicting_groups)} hash groups"
        )

    # Group identical byte-for-byte recordings so they cannot cross the holdout.
    # Five folds approximate the requested 20% test partition; for other values,
    # choose the nearest feasible fold count and report the realized fraction.
    split_folds = max(2, round(1.0 / test_size))
    holdout_splitter = StratifiedGroupKFold(
        n_splits=split_folds, shuffle=True, random_state=seed
    )
    train_idx, test_idx = next(holdout_splitter.split(x, y, groups))
    x_train, x_test = x[train_idx], x[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    train_groups = groups[train_idx]
    test_groups = groups[test_idx]
    if set(train_groups) & set(test_groups):
        raise RuntimeError("Exact duplicate audio content crossed the holdout split")
    model = make_pipeline(
        StandardScaler(),
        SVC(C=10.0, kernel="rbf", gamma="scale", class_weight="balanced"),
    )
    cv_splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=seed
    )
    cv_scores = cross_val_score(
        model,
        x_train,
        y_train,
        cv=cv_splitter,
        groups=train_groups,
        scoring="f1_macro",
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    report = classification_report(
        y_test, predictions, labels=classes, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=classes)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model_path = destination / "iitk_logmel_svc.joblib"
    joblib.dump(
        {
            "model": model,
            "classes": classes,
            "sample_rate_hz": SAMPLE_RATE,
            "sample_count": SAMPLE_COUNT,
            "feature_config": {
                "representation": "log-mel summary",
                "mel_bands": MEL_BANDS,
                "n_fft": N_FFT,
                "hop_length": HOP_LENGTH,
                "summary_statistics": ["mean", "std", "p10", "p90"],
            },
            "license_id": str(license_id),
            "training_file_hashes": [file_records[int(i)] for i in train_idx],
        },
        model_path,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "train_cv_macro_f1_mean": float(np.mean(cv_scores)),
        "train_cv_macro_f1_std": float(np.std(cv_scores)),
        "per_class": report,
        "confusion_matrix": matrix.astype(int).tolist(),
    }
    payload = {
        "status": "exploratory_within_machine_only",
        "dataset": "IITK single-stage reciprocating air compressor",
        "recording_count": int(y.size),
        "class_counts": dict(sorted(counts.items())),
        "sample_rate_hz": SAMPLE_RATE,
        "samples_per_recording": SAMPLE_COUNT,
        "duration_seconds": SAMPLE_COUNT / SAMPLE_RATE,
        "feature_dimension": int(x.shape[1]),
        "split": {
            "method": "stratified group holdout by exact WAV SHA-256",
            "requested_test_size": test_size,
            "realized_test_size": float(test_idx.size / y.size),
            "unique_content_groups": int(np.unique(groups).size),
            "duplicate_recordings": int(y.size - np.unique(groups).size),
            "train_unique_content_groups": int(np.unique(train_groups).size),
            "test_unique_content_groups": int(np.unique(test_groups).size),
            "seed": seed,
            "train_recordings": int(y_train.size),
            "test_recordings": int(y_test.size),
            "train_indices": [int(i) for i in train_idx],
            "test_indices": [int(i) for i in test_idx],
        },
        "metrics": metrics,
        "model_file": model_path.name,
        "limitations": [
            "All recordings come from one physical compressor.",
            "Session IDs and microphone-position metadata are unavailable.",
            "Exact SHA-256 grouping prevents byte-identical files crossing partitions but does not detect near-duplicates or shared recording sessions.",
            "The grouped recording-level split is exploratory and may still contain acquisition/session leakage.",
            "Do not claim performance on unseen machines, compressor families, or field installations.",
            "The seven fault labels are seeded states, not per-record teardown-confirmed diagnoses.",
        ],
        "citation": (
            "Verma et al. (2016), Intelligent Condition Based Monitoring using Acoustic "
            "Signals for Air Compressors, IEEE Transactions on Reliability, 65(1), 291-309."
        ),
    }
    report_path = destination / "iitk_audio_benchmark.json"
    report_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload
