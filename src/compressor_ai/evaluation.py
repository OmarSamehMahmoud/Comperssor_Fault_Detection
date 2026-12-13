"""Machine-disjoint evaluation for healthy-baseline anomaly screening."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from compressor_ai.anomaly import RobustBaselineDetector
from compressor_ai.audio import frame_audio, load_audio
from compressor_ai.features import extract_features


def evaluate_baseline(
    manifest_path: str | Path,
    artifact_path: str | Path,
    output_path: str | Path,
    *,
    min_holdout_machines: int = 2,
    min_sensitivity: float = 0.90,
    min_specificity: float = 0.90,
) -> dict[str, Any]:
    """Evaluate anomaly-vs-healthy screening on machines unseen during training.

    Labels must be exactly 'healthy' or 'abnormal'. No named fault classes are
    inferred. Thresholds are fixed by the artifact; the holdout is not tuned.
    """
    from compressor_ai.training import load_baseline_artifact

    artifact = load_baseline_artifact(artifact_path)
    manifest_file = Path(manifest_path).resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    records = manifest.get("recordings")
    if not isinstance(records, list) or not records:
        raise ValueError("evaluation manifest must contain recordings")
    if min_holdout_machines < 2:
        raise ValueError("at least two holdout machines are required")
    if not 0 < min_sensitivity <= 1 or not 0 < min_specificity <= 1:
        raise ValueError("evaluation gates must be within (0, 1]")

    trained_machines = {str(item["machine_id"]) for item in artifact["recordings"]}
    holdout_machines: set[str] = set()
    sessions: set[str] = set()
    labels: list[int] = []
    predictions: list[int] = []
    samples: list[dict[str, Any]] = []
    detector = RobustBaselineDetector(
        threshold=float(artifact["threshold"]),
        median_=np.asarray(artifact["median"], dtype=float),
        scale_=np.asarray(artifact["scale"], dtype=float),
    )

    for item in records:
        if not isinstance(item, dict):
            raise TypeError("each evaluation entry must be an object")
        label = str(item.get("label", "")).strip().lower()
        if label not in {"healthy", "abnormal"}:
            raise ValueError("evaluation labels must be healthy or abnormal only")
        if str(item.get("compressor_family", "")).strip().lower() != artifact["compressor_family"]:
            raise ValueError("evaluation compressor family does not match the model")
        if str(item.get("operating_condition", "")).strip().lower() != artifact["operating_condition"]:
            raise ValueError("evaluation operating condition does not match the model")
        machine = str(item.get("machine_id", "")).strip()
        session = str(item.get("session_id", "")).strip()
        if not machine or not session:
            raise ValueError("machine_id and session_id are required for evaluation")
        if machine in trained_machines:
            raise ValueError("holdout machine overlaps training machines")
        audio_path = (manifest_file.parent / str(item.get("path", ""))).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        recording = load_audio(audio_path)
        frame_length = min(recording.sample_rate, recording.samples.size)
        frames = frame_audio(recording.samples, frame_length, max(1, frame_length // 2))
        matrix, names = extract_features(frames, recording.sample_rate)
        if list(names) != artifact["feature_names"]:
            raise ValueError("evaluation feature schema does not match model")
        score = float(np.max(detector.score_samples(matrix)))
        predicted = int(score >= detector.threshold)
        actual = int(label == "abnormal")
        labels.append(actual)
        predictions.append(predicted)
        holdout_machines.add(machine)
        sessions.add(session)
        samples.append({
            "path": str(item["path"]), "machine_id": machine, "session_id": session,
            "actual": label, "predicted": "abnormal" if predicted else "healthy",
            "max_deviation_score": score,
        })

    if len(holdout_machines) < min_holdout_machines:
        raise ValueError(f"at least {min_holdout_machines} distinct holdout machines are required")
    if len(set(labels)) != 2:
        raise ValueError("evaluation requires both healthy and abnormal recordings")

    actual = np.asarray(labels, dtype=int)
    predicted = np.asarray(predictions, dtype=int)
    tp = int(np.sum((actual == 1) & (predicted == 1)))
    tn = int(np.sum((actual == 0) & (predicted == 0)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    balanced_accuracy = (sensitivity + specificity) / 2
    gate_passed = sensitivity >= min_sensitivity and specificity >= min_specificity
    payload: dict[str, Any] = {
        "schema": "compressor-ai-holdout-evaluation/v1",
        "status": "eligible_for_review" if gate_passed else "research_unvalidated",
        "model_artifact_sha256": artifact["artifact_sha256"],
        "compressor_family": artifact["compressor_family"],
        "operating_condition": artifact["operating_condition"],
        "split_policy": "strict_machine_disjoint_holdout",
        "training_machine_count": len(trained_machines),
        "holdout_machine_count": len(holdout_machines),
        "holdout_session_count": len(sessions),
        "recording_count": len(samples),
        "confusion_matrix": {"true_positive": tp, "true_negative": tn,
                             "false_positive": fp, "false_negative": fn},
        "metrics": {"sensitivity": sensitivity, "specificity": specificity,
                    "precision": precision, "f1": f1,
                    "balanced_accuracy": balanced_accuracy},
        "gates": {"minimum_sensitivity": min_sensitivity,
                  "minimum_specificity": min_specificity, "passed": gate_passed},
        "samples": samples,
        "approval": "not_approved_manual_review_required",
        "limitations": [
            "Binary acoustic deviation screening only; no named fault diagnosis.",
            "Evaluation evidence does not establish field or cross-family validity.",
            "Passing gates only makes the model eligible for human review.",
        ],
    }
    payload["report_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload
