"""Curated healthy-only baseline training with explicit provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from compressor_ai.anomaly import RobustBaselineDetector
from compressor_ai.audio import frame_audio, load_audio
from compressor_ai.features import extract_features
from compressor_ai.signature import compare_signature

ARTIFACT_SCHEMA = "compressor-ai-healthy-baseline/v1"

def _canonical_json(value: dict[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def train_healthy_baseline(manifest_path: str | Path, output_path: str | Path, *,
    expected_family: str, expected_operating_condition: str, min_sessions: int = 3,
    threshold: float = 4.5) -> dict[str, Any]:
    """Train only from explicitly curated healthy recordings."""
    manifest_file = Path(manifest_path).resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    records = manifest.get("recordings")
    if not isinstance(records, list) or len(records) < 2:
        raise ValueError("manifest must contain at least two curated recordings")
    family, condition = expected_family.strip().lower(), expected_operating_condition.strip().lower()
    if not family or not condition:
        raise ValueError("expected_family and expected_operating_condition are required")
    sessions, machines, blocks, provenance = set(), set(), [], []
    expected_names = None
    sample_rates, microphone_types, microphone_positions = set(), set(), set()
    microphone_type_count = microphone_position_count = 0
    microphone_distances, rpms, loads = [], [], []
    for item in records:
        if not isinstance(item, dict):
            raise TypeError("each recording entry must be an object")
        if str(item.get("label", "")).strip().lower() != "healthy":
            raise ValueError("training manifest may contain healthy recordings only")
        if str(item.get("compressor_family", "")).strip().lower() != family:
            raise ValueError("all recordings must match the requested compressor family")
        if str(item.get("operating_condition", "")).strip().lower() != condition:
            raise ValueError("all recordings must match the requested operating condition")
        machine, session = str(item.get("machine_id", "")).strip(), str(item.get("session_id", "")).strip()
        if not machine or not session:
            raise ValueError("machine_id and session_id are required for provenance")
        audio_path = (manifest_file.parent / str(item.get("path", ""))).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        recording = load_audio(audio_path)
        sample_rates.add(int(recording.sample_rate))
        mic_type = item.get("microphone_type") or item.get("microphone")
        mic_position = item.get("microphone_position")
        if mic_type:
            microphone_type_count += 1
            microphone_types.add(str(mic_type).strip().casefold())
        if mic_position:
            microphone_position_count += 1
            microphone_positions.add(str(mic_position).strip().casefold())
        if item.get("microphone_distance_m") is not None:
            distance = float(item["microphone_distance_m"])
            if not np.isfinite(distance) or distance <= 0:
                raise ValueError("microphone_distance_m must be finite and positive")
            microphone_distances.append(distance)
        rpm_value = item.get("rpm", item.get("observed_speed_rpm"))
        if rpm_value is not None:
            rpm = float(rpm_value)
            if not np.isfinite(rpm) or rpm <= 0:
                raise ValueError("rpm must be finite and positive")
            rpms.append(rpm)
        load_value = item.get("load_percent", item.get("load"))
        if load_value is not None:
            if isinstance(load_value, str):
                load_value = load_value.strip().removesuffix("%")
            try:
                load = float(load_value)
            except (TypeError, ValueError):
                load = None
            if load is not None:
                if not np.isfinite(load) or not 0 <= load <= 100:
                    raise ValueError("numeric load must be between 0 and 100 percent")
                loads.append(load)
        frame_length = min(recording.sample_rate, recording.samples.size)
        frames = frame_audio(recording.samples, frame_length, max(1, frame_length // 2))
        matrix, names = extract_features(frames, recording.sample_rate)
        if expected_names is not None and names != expected_names:
            raise ValueError("inconsistent feature schema")
        expected_names = names
        blocks.append(matrix); sessions.add(session); machines.add(machine)
        provenance.append({"path": str(item["path"]), "sha256": _sha256(audio_path),
                           "machine_id": machine, "session_id": session})
    if len(sessions) < min_sessions:
        raise ValueError(f"at least {min_sessions} distinct sessions are required")
    if len(machines) < 2:
        raise ValueError("healthy baseline requires recordings from at least two machines")
    if len(sample_rates) != 1:
        raise ValueError("all healthy signature recordings must use the same sample rate")
    if len(microphone_types) > 1 or len(microphone_positions) > 1:
        raise ValueError("healthy signature recordings must use a consistent microphone type and position")
    features = np.vstack(blocks)
    detector = RobustBaselineDetector(threshold=threshold).fit(features)
    distance_median = float(np.median(microphone_distances)) if len(microphone_distances) == len(records) else None
    if distance_median is not None and any(abs(value-distance_median) > max(0.05,distance_median*0.20) for value in microphone_distances):
        distance_median = None
    signature_profile = {
        "feature_names": list(expected_names or ()),
        "feature_q05": np.quantile(features,0.05,axis=0).tolist(),
        "feature_median": np.median(features,axis=0).tolist(),
        "feature_q95": np.quantile(features,0.95,axis=0).tolist(),
        "reference_context": {
            "sample_rate_hz": next(iter(sample_rates)),
            "microphone_type": next(iter(microphone_types)) if len(microphone_types)==1 and microphone_type_count==len(records) else None,
            "microphone_position": next(iter(microphone_positions)) if len(microphone_positions)==1 and microphone_position_count==len(records) else None,
            "microphone_distance_m": distance_median,
            "rpm_min": min(rpms) if len(rpms)==len(records) else None,
            "rpm_max": max(rpms) if len(rpms)==len(records) else None,
            "rpm_median": float(np.median(rpms)) if len(rpms)==len(records) else None,
            "load_min": min(loads) if len(loads)==len(records) else None,
            "load_max": max(loads) if len(loads)==len(records) else None,
            "load_median": float(np.median(loads)) if len(loads)==len(records) else None,
        },
    }
    payload = {
        "schema": ARTIFACT_SCHEMA, "status": "research_unvalidated",
        "intended_use": "healthy-baseline acoustic deviation screening only",
        "prohibited_claims": ["validated compressor fault diagnosis", "named fault classification",
                              "cross-family generalization"],
        "compressor_family": family, "operating_condition": condition,
        "feature_names": list(expected_names or ()), "threshold": float(threshold),
        "median": detector.median_.tolist(), "scale": detector.scale_.tolist(),
        "training_frame_count": int(features.shape[0]), "training_recording_count": len(provenance),
        "distinct_machine_count": len(machines), "distinct_session_count": len(sessions),
        "recordings": provenance,
        "acoustic_signature": signature_profile,
        "evaluation": {"status": "not_evaluated", "holdout_required": True,
                       "split_unit": "machine_and_session"},
    }
    payload["artifact_sha256"] = hashlib.sha256(_canonical_json(payload)).hexdigest()
    destination = Path(output_path); destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload

def load_baseline_artifact(path: str | Path) -> dict[str, Any]:
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    if artifact.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError("unsupported baseline artifact schema")
    claimed = artifact.pop("artifact_sha256", None)
    actual = hashlib.sha256(_canonical_json(artifact)).hexdigest()
    artifact["artifact_sha256"] = claimed
    if not claimed or claimed != actual:
        raise ValueError("baseline artifact integrity check failed")
    if artifact.get("status") != "research_unvalidated":
        raise ValueError("artifact status is not eligible for research screening")
    return artifact

def score_audio(path: str | Path, artifact_path: str | Path, *, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return baseline deviation and optional healthy-signature comparison, never a fault diagnosis."""
    artifact = load_baseline_artifact(artifact_path)
    recording = load_audio(path)
    frame_length = min(recording.sample_rate, recording.samples.size)
    frames = frame_audio(recording.samples, frame_length, max(1, frame_length // 2))
    matrix, names = extract_features(frames, recording.sample_rate)
    if list(names) != artifact["feature_names"]:
        raise ValueError("recording feature schema does not match baseline")
    detector = RobustBaselineDetector(threshold=float(artifact["threshold"]),
        median_=np.asarray(artifact["median"], dtype=float),
        scale_=np.asarray(artifact["scale"], dtype=float))
    signature_comparison = compare_signature(
        matrix, names, artifact.get("acoustic_signature", {}), context
    ) if artifact.get("acoustic_signature") else {
        "status": "signature_unavailable", "comparable": False,
        "feature_comparisons": [],
        "interpretation": "This artifact does not contain a healthy acoustic signature profile.",
    }
    scores = detector.score_samples(matrix)
    flagged = scores >= detector.threshold
    flagged_indices = np.flatnonzero(flagged)
    longest_run = 0
    current_run = 0
    for is_flagged in flagged:
        current_run = current_run + 1 if bool(is_flagged) else 0
        longest_run = max(longest_run, current_run)
    frame_count = int(scores.size)
    flagged_count = int(np.sum(flagged))
    flagged_ratio = float(flagged_count / frame_count)
    # Conservative persistence indicator: multiple adjacent anomalous frames
    # or at least 20% of the recording's frames. This is a review candidate,
    # not a production alarm.
    persistent_candidate = bool(longest_run >= 2 or flagged_ratio >= 0.20)
    frame_hop_seconds = (frame_length // 2) / recording.sample_rate
    return {
        "status": "research_unvalidated",
        "compressor_family": artifact["compressor_family"],
        "operating_condition": artifact["operating_condition"],
        "anomaly_candidate": bool(flagged_count > 0),
        "persistence_candidate": persistent_candidate,
        "signature_comparison": signature_comparison,
        "max_deviation_score": float(np.max(scores)),
        "median_deviation_score": float(np.median(scores)),
        "p95_deviation_score": float(np.quantile(scores, 0.95)),
        "threshold": detector.threshold,
        "frame_summary": {
            "frame_count": frame_count,
            "flagged_frame_count": flagged_count,
            "flagged_frame_ratio": flagged_ratio,
            "longest_consecutive_flagged_frames": int(longest_run),
            "frame_hop_seconds": float(frame_hop_seconds),
            "flagged_frame_indices": flagged_indices.astype(int).tolist(),
            "flagged_frame_start_seconds": (
                flagged_indices.astype(float) * frame_hop_seconds
            ).tolist(),
        },
        "message": (
            "Acoustic deviation screening only. Persistence is a review candidate, "
            "not a validated fault diagnosis or production alarm."
        ),
    }

def main() -> None:
    """Command-line entry point for training, evaluation, and registry operations."""
    from compressor_ai.evaluation import evaluate_baseline
    from compressor_ai.registry import attach_evaluation, list_models, register_model

    parser = argparse.ArgumentParser(prog="compressor-ai")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train-baseline", help="Train a curated healthy-only baseline")
    train.add_argument("--manifest", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--family", required=True)
    train.add_argument("--condition", required=True)
    train.add_argument("--min-sessions", type=int, default=3)
    train.add_argument("--threshold", type=float, default=4.5)
    score = commands.add_parser("score", help="Score audio against a research baseline")
    score.add_argument("--audio", required=True)
    score.add_argument("--model", required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate on unseen machines")
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--min-sensitivity", type=float, default=0.90)
    evaluate.add_argument("--min-specificity", type=float, default=0.90)
    register = commands.add_parser("register", help="Register a research model artifact")
    register.add_argument("--model", required=True)
    register.add_argument("--database", default="./var/compressor_ai/model_registry.sqlite3")
    attach = commands.add_parser("attach-evaluation", help="Attach a holdout report to a model")
    attach.add_argument("--model-id", required=True)
    attach.add_argument("--report", required=True)
    attach.add_argument("--database", default="./var/compressor_ai/model_registry.sqlite3")
    listing = commands.add_parser("list-models", help="List registered model versions")
    listing.add_argument("--database", default="./var/compressor_ai/model_registry.sqlite3")
    args = parser.parse_args()

    if args.command == "train-baseline":
        result = train_healthy_baseline(args.manifest, args.output,
            expected_family=args.family, expected_operating_condition=args.condition,
            min_sessions=args.min_sessions, threshold=args.threshold)
    elif args.command == "score":
        result = score_audio(args.audio, args.model)
    elif args.command == "evaluate":
        result = evaluate_baseline(args.manifest, args.model, args.output,
            min_sensitivity=args.min_sensitivity, min_specificity=args.min_specificity)
    elif args.command == "register":
        result = register_model(args.database, args.model)
    elif args.command == "attach-evaluation":
        result = attach_evaluation(args.database, args.model_id, args.report)
    else:
        result = list_models(args.database)
    print(json.dumps(result, indent=2))
