"""DCASE 2024 AirCompressor benchmark: healthy-only fit and recording-level evaluation.

The benchmark is a single-channel acoustic anomaly-screening experiment. It is
not a multi-family compressor diagnostic model or a validated fault classifier.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from compressor_ai.anomaly import RobustBaselineDetector
from compressor_ai.audio import frame_audio, load_audio
from compressor_ai.features import extract_features

TRAIN_URL = (
    "https://zenodo.org/records/11259435/files/"
    "eval_data_AirCompressor_train.zip?download=1"
)
TEST_URL = (
    "https://zenodo.org/records/11363076/files/"
    "eval_data_AirCompressor_test.zip?download=1"
)
TRAIN_MD5 = "70990359b788d61af1267da176ae0832"
TEST_MD5 = "5a4a326e864592be0e7125676dec46f8"
GROUND_TRUTH_URL = (
    "https://raw.githubusercontent.com/nttcslab/dcase2024_task2_evaluator/"
    "main/ground_truth_domain/ground_truth_AirCompressor_section_00_test.csv"
)
LICENSE = "CC BY-NC-SA 4.0"
SCHEMA = "compressor-ai-dcase-air-compressor/v1"


def file_digest(path: Path, algorithm: str = "md5") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(url: str, destination: Path, expected_md5: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and file_digest(destination) == expected_md5:
        return
    request = urllib.request.Request(url, headers={"User-Agent": "compressor-ai/0.1"})
    with (
        urllib.request.urlopen(request, timeout=90) as response,
        destination.open("wb") as output,
    ):
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    actual = file_digest(destination)
    if actual != expected_md5:
        destination.unlink(missing_ok=True)
        raise ValueError(
            f"MD5 mismatch for {destination.name}: expected {expected_md5}, got {actual}"
        )


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
        bundle.extractall(destination)


def find_audio_dir(root: Path, split: str) -> Path:
    candidates = [
        path for path in root.rglob(split)
        if path.is_dir() and any(path.rglob("*.wav"))
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one extracted {split!r} WAV directory under {root}; "
            f"found {[str(path) for path in candidates]}"
        )
    return candidates[0]


def read_ground_truth(path: Path) -> dict[str, int]:
    labels: dict[str, int] = {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) != 2:
                raise ValueError(f"Invalid ground-truth row: {row}")
            filename, raw_label = row[0].strip(), row[1].strip()
            if not filename.lower().endswith(".wav") or raw_label not in {"0", "1"}:
                raise ValueError(f"Invalid ground-truth entry: {row}")
            if filename in labels:
                raise ValueError(f"Duplicate ground-truth filename: {filename}")
            labels[filename] = int(raw_label)
    if not labels:
        raise ValueError("Official ground-truth file is empty")
    return labels


def download_ground_truth(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        GROUND_TRUTH_URL, headers={"User-Agent": "compressor-ai/0.1"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        destination.write_bytes(response.read())
    read_ground_truth(destination)

def recording_features(path: Path) -> tuple[np.ndarray, tuple[str, ...]]:
    audio = load_audio(path)
    if audio.samples.size < audio.sample_rate:
        raise ValueError(f"Recording is shorter than one second: {path}")
    frame_length = min(audio.sample_rate, audio.samples.size)
    frames = frame_audio(audio.samples, frame_length, max(1, frame_length // 2))
    return extract_features(frames, audio.sample_rate)


def recording_score(path: Path, detector: RobustBaselineDetector,
                    expected_names: tuple[str, ...]) -> float:
    matrix, names = recording_features(path)
    if names != expected_names:
        raise ValueError(f"Feature schema mismatch in {path}")
    # One score per original recording; frames are never treated as independent
    # train/test examples.
    return float(np.max(detector.score_samples(matrix)))


def roc_auc(labels: list[int], scores: list[float]) -> float:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Evaluation requires both normal and anomalous recordings")
    order = np.argsort(np.asarray(scores, dtype=float), kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = np.asarray(scores, dtype=float)[order]
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = float(np.sum(ranks[np.asarray(labels) == 1]))
    return (positive_rank_sum - positives * (positives + 1) / 2) / (
        positives * negatives
    )


def classification_metrics(labels: list[int], predictions: list[int]) -> dict[str, Any]:
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions, strict=True))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions, strict=True))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions, strict=True))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "precision": precision,
        "sensitivity_recall": recall,
        "specificity": specificity,
        "f1": f1,
        "accuracy": (tp + tn) / len(labels),
    }


def run_pipeline(
    train_dir: Path, test_dir: Path, ground_truth_path: Path, output_dir: Path
) -> dict[str, Any]:
    train_files = sorted(train_dir.rglob("*.wav"))
    test_files = sorted(test_dir.rglob("*.wav"))
    if len(train_files) != 1000:
        raise ValueError(f"Expected 1000 official normal training clips, found {len(train_files)}")
    if len(test_files) != 200:
        raise ValueError(f"Expected 200 official evaluation clips, found {len(test_files)}")
    if any("_normal_" not in path.stem.casefold() for path in train_files):
        raise ValueError("DCASE training split must contain normal recordings only")
    ground_truth = read_ground_truth(ground_truth_path)
    test_by_name = {path.name: path for path in test_files}
    if set(test_by_name) != set(ground_truth):
        missing = sorted(set(test_by_name) - set(ground_truth))
        extra = sorted(set(ground_truth) - set(test_by_name))
        raise ValueError(
            f"Test files do not match official ground truth; missing labels={missing[:5]}, "
            f"unknown labels={extra[:5]}"
        )
    test_files = [test_by_name[name] for name in sorted(ground_truth)]

    matrices: list[np.ndarray] = []
    names_expected: tuple[str, ...] | None = None
    sample_rates: set[int] = set()
    for path in train_files:
        audio = load_audio(path)
        sample_rates.add(audio.sample_rate)
        matrix, names = recording_features(path)
        if names_expected is not None and names != names_expected:
            raise ValueError("Inconsistent feature names in training recordings")
        names_expected = names
        matrices.append(matrix)
    if len(sample_rates) != 1:
        raise ValueError(f"Expected one sample rate in this benchmark, got {sample_rates}")
    assert names_expected is not None

    detector = RobustBaselineDetector(threshold=4.5).fit(
        np.vstack(matrices), feature_names=names_expected
    )
    train_scores = [
        recording_score(path, detector, names_expected) for path in train_files
    ]
    # Threshold is calibrated from training-normal recordings only. The official
    # test labels are not used to select or tune the threshold.
    threshold = float(np.quantile(np.asarray(train_scores), 0.95))
    if not math.isfinite(threshold):
        raise ValueError("Training threshold is not finite")
    detector.threshold = max(threshold, 1e-8)

    labels = [ground_truth[path.name] for path in test_files]
    scores = [recording_score(path, detector, names_expected) for path in test_files]
    predictions = [int(score >= detector.threshold) for score in scores]
    metrics = classification_metrics(labels, predictions)
    report = {
        "schema": SCHEMA,
        "status": "research_unvalidated",
        "task": "healthy-only acoustic anomaly screening",
        "dataset": {
            "name": "DCASE 2024 Task 2 Additional Training + Evaluation",
            "machine_type": "AirCompressor",
            "machine_description": "Air compressor with an air blow gun",
            "license": LICENSE,
            "training_recordings": len(train_files),
            "test_recordings": len(test_files),
            "training_archive_md5": TRAIN_MD5,
            "test_archive_md5": TEST_MD5,
            "training_record": "https://zenodo.org/records/11259435",
            "evaluation_record": "https://zenodo.org/records/11363076",
            "ground_truth_source": GROUND_TRUTH_URL,
        },
        "protocol": {
            "split_unit": "original_recording",
            "test_labels_used_for_threshold_selection": False,
            "training_label_policy": "normal_only",
            "aggregation": "maximum frame-level robust deviation per recording",
            "threshold_policy": "95th percentile of training-normal recording scores",
            "machine_disjoint_claim": False,
            "single_channel_dataset": True,
        },
        "model": {
            "type": "robust_median_mad_baseline",
            "feature_names": list(names_expected),
            "median": detector.median_.tolist() if detector.median_ is not None else [],
            "scale": detector.scale_.tolist() if detector.scale_ is not None else [],
            "threshold": detector.threshold,
            "training_frame_count": int(sum(item.shape[0] for item in matrices)),
        },
        "metrics": {
            "roc_auc": roc_auc(labels, scores),
            **metrics,
        },
        "limitations": [
            "One DCASE air-compressor use case; not universal across compressor families.",
            "Anomaly screening only; does not identify named mechanical fault types.",
            "Recording-disjoint benchmark protocol; no machine-disjoint generalization claim.",
            "Research benchmark results do not establish field or production validity.",
        ],
        "per_recording": [
            {
                "file": path.name,
                "label": "anomaly" if label else "normal",
                "score": score,
                "prediction": "anomaly_candidate" if prediction else "within_baseline",
            }
            for path, label, score, prediction in zip(
                test_files, labels, scores, predictions, strict=True
            )
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "schema": SCHEMA,
        "status": "research_unvalidated",
        "dataset": report["dataset"],
        "protocol": report["protocol"],
        "model": report["model"],
        "limitations": report["limitations"],
    }
    (output_dir / "dcase_air_compressor_model.json").write_text(
        json.dumps(artifact, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "dcase_air_compressor_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/dcase2024"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/dcase2024"))
    parser.add_argument("--download", action="store_true")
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
    ground_truth_path = (
        data_root / "ground_truth" / "ground_truth_AirCompressor_section_00_test.csv"
    )
    if args.download or not ground_truth_path.is_file():
        download_ground_truth(ground_truth_path)
    train_dir = find_audio_dir(data_root / "train_extract", "train")
    test_dir = find_audio_dir(data_root / "test_extract", "test")
    report = run_pipeline(train_dir, test_dir, ground_truth_path, args.output_dir.resolve())
    print(json.dumps(report["metrics"], indent=2))
    print(f"Report: {args.output_dir.resolve() / 'dcase_air_compressor_report.json'}")


if __name__ == "__main__":
    main()
