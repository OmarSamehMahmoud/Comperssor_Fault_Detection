"""Controlled IITK classifier comparison on one shared grouped audio split."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import soundfile as sf
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from compressor_ai.iitk_audio_benchmark import (
    CLASS_FOLDERS,
    SAMPLE_COUNT,
    SAMPLE_RATE,
    extract_logmel_summary,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_iitk_model_comparison(
    dataset_root: str | Path,
    output_dir: str | Path,
    *,
    license_id: str,
    license_reviewed: bool = False,
    expected_per_class: int | None = 225,
    test_size: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare compact classical classifiers with identical data and holdout."""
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
    hashes: list[str] = []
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
            hashes.append(_sha256(path))

    x = np.vstack(features)
    y = np.asarray(labels)
    groups = np.asarray(hashes)
    group_labels: dict[str, set[str]] = {}
    for group, label in zip(groups, y, strict=True):
        group_labels.setdefault(str(group), set()).add(str(label))
    if any(len(values) > 1 for values in group_labels.values()):
        raise ValueError("Identical WAV content appears under conflicting labels")

    folds = max(2, round(1.0 / test_size))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    train_idx, test_idx = next(splitter.split(x, y, groups))
    if set(groups[train_idx]) & set(groups[test_idx]):
        raise RuntimeError("Exact duplicate audio content crossed the holdout split")
    x_train, x_test = x[train_idx], x[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    classes = sorted(set(labels))

    models = {
        "logmel_rbf_svm": make_pipeline(
            StandardScaler(),
            SVC(C=10.0, kernel="rbf", gamma="scale", class_weight="balanced"),
        ),
        "logmel_extra_trees": ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "logmel_random_forest": RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(x_train, y_train)
        training_seconds = time.perf_counter() - started
        predictions = model.predict(x_test)
        latencies = []
        for row in x_test[: min(50, len(x_test))]:
            tick = time.perf_counter_ns()
            model.predict(row.reshape(1, -1))
            latencies.append((time.perf_counter_ns() - tick) / 1_000_000.0)
        model_path = destination / f"{name}.joblib"
        joblib.dump(
            {
                "model": model,
                "classes": classes,
                "sample_rate_hz": SAMPLE_RATE,
                "sample_count": SAMPLE_COUNT,
                "feature_config": {
                    "representation": "64-band Log-Mel summary",
                    "feature_dimension": 256,
                    "summary_statistics": ["mean", "std", "p10", "p90"],
                },
                "license_id": str(license_id),
            },
            model_path,
        )
        results[name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro")),
            "training_seconds": float(training_seconds),
            "single_recording_inference_ms_median": float(np.median(latencies)),
            "model_size_bytes": int(model_path.stat().st_size),
            "model_file": model_path.name,
        }

    ranked = sorted(results, key=lambda key: results[key]["macro_f1"], reverse=True)
    report = {
        "status": "exploratory_within_machine_only",
        "dataset": "IITK single-stage reciprocating air compressor",
        "recording_count": int(y.size),
        "class_counts": dict(sorted(counts.items())),
        "sample_rate_hz": SAMPLE_RATE,
        "duration_seconds": SAMPLE_COUNT / SAMPLE_RATE,
        "feature_dimension": int(x.shape[1]),
        "split": {
            "method": "stratified group holdout by exact WAV SHA-256",
            "requested_test_size": test_size,
            "realized_test_size": float(test_idx.size / y.size),
            "unique_content_groups": int(np.unique(groups).size),
            "duplicate_recordings": int(y.size - np.unique(groups).size),
            "train_recordings": int(y_train.size),
            "test_recordings": int(y_test.size),
            "seed": seed,
        },
        "models": results,
        "ranking_by_macro_f1": ranked,
        "limitations": [
            "All recordings come from one physical compressor.",
            "Session IDs and microphone-position metadata are unavailable.",
            "Exact SHA-256 grouping does not detect near-duplicates or shared recording sessions.",
            "Do not claim performance on unseen machines, compressor families, or field installations.",
            "The seven fault labels are seeded states, not per-record teardown-confirmed diagnoses.",
            "Inference timing is measured on the CI host and is not a measurement of the user's PC.",
        ],
        "citation": (
            "Verma et al. (2016), Intelligent Condition Based Monitoring using Acoustic "
            "Signals for Air Compressors, IEEE Transactions on Reliability, 65(1), 291-309."
        ),
    }
    (destination / "iitk_model_comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report
