"""Exploratory tabular benchmark for the published IITK feature-only Parquet table.

This is separate from waveform/audio training. The source contains one physical
machine and no session identifiers, so stratified CV cannot establish
machine- or session-independent generalization.
"""
from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATASET_URL = (
    "https://huggingface.co/datasets/EitaNis/iitk-compressor-bearing/"
    "resolve/main/benchmark/test.parquet"
)
TARGET = "native_fault_label"
FEATURES = (
    "band_0_200_frac", "band_200_500_frac", "band_500_1000_frac",
    "band_1000_2000_frac", "band_2000_4000_frac", "kurtosis",
    "crest_factor", "spectral_centroid_frac",
)

def load_feature_table(source: str = DATASET_URL) -> pd.DataFrame:
    """Download and load the public Parquet feature table."""
    request = urllib.request.Request(source, headers={"User-Agent": "compressor-ai-research/0.1"})
    with urllib.request.urlopen(request, timeout=90) as response:
        payload = response.read()
    frame = pd.read_parquet(io.BytesIO(payload))
    required = {TARGET, *FEATURES, "machine", "source_file", "sample_rate_is_unverified"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"IITK feature table is missing required columns: {missing}")
    return frame

def evaluate_feature_table(frame: pd.DataFrame, *, folds: int = 5, seed: int = 42) -> dict[str, Any]:
    """Run exploratory stratified CV; never represent this as an independent test."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    data = frame.dropna(subset=[TARGET]).copy()
    counts = data[TARGET].value_counts()
    if len(counts) < 2 or int(counts.min()) < folds:
        raise ValueError("Each target class must contain at least folds rows")
    if data["machine"].nunique(dropna=False) != 1:
        raise ValueError("Expected the published single-machine IITK companion table")
    if not data["sample_rate_is_unverified"].fillna(False).astype(bool).all():
        raise ValueError("Unexpected sample-rate provenance; review before benchmarking")
    x = data.loc[:, FEATURES].apply(pd.to_numeric, errors="coerce")
    y = data[TARGET].astype(str)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    models = {
        "extra_trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1
            ),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1
            ),
        ),
        "rbf_svm": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            SVC(C=1.0, kernel="rbf", class_weight="balanced"),
        ),
    }
    labels = sorted(y.unique())
    results: dict[str, Any] = {
        "dataset": "EitaNis/iitk-compressor-bearing benchmark/test.parquet",
        "task": "8-state classification from published engineered tabular features",
        "rows": len(data),
        "class_counts": {str(k): int(v) for k, v in counts.sort_index().items()},
        "feature_columns": list(FEATURES),
        "physical_machines": int(data["machine"].nunique()),
        "sample_rate_is_unverified": True,
        "validation": {
            "method": f"{folds}-fold stratified cross-validation",
            "seed": seed,
            "independent_test_set": False,
            "session_grouping_available": False,
            "interpretation": "Exploratory only: one physical machine, no recording-session IDs; scores may reflect session confounds and do not establish generalization.",
        },
        "models": {},
    }
    for name, estimator in models.items():
        predictions = cross_val_predict(estimator, x, y, cv=splitter, n_jobs=1)
        results["models"][name] = {
            "macro_f1": float(f1_score(y, predictions, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
            "confusion_matrix_labels": labels,
            "confusion_matrix": confusion_matrix(y, predictions, labels=labels).tolist(),
            "per_class": classification_report(y, predictions, labels=labels, output_dict=True, zero_division=0),
        }
    return results

def run_benchmark(
    source: str = DATASET_URL,
    output_dir: str | Path = "artifacts/iitk_features",
    *,
    folds: int = 5,
    seed: int = 42,
):
    frame = load_feature_table(source)
    report = evaluate_feature_table(frame, folds=folds, seed=seed)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    report_file = destination / "iitk_feature_benchmark.json"
    report_file.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8"
    )
    return report

if __name__ == "__main__":
    result = run_benchmark()
    for name, metrics in result["models"].items():
        print(f"{name}: macro-F1={metrics['macro_f1']:.4f}, balanced-accuracy={metrics['balanced_accuracy']:.4f}")