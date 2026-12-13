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
    features = np.vstack(blocks)
    detector = RobustBaselineDetector(threshold=threshold).fit(features)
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

def score_audio(path: str | Path, artifact_path: str | Path) -> dict[str, Any]:
    """Return deviation scores only; never emit a fault name or diagnosis."""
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
    scores = detector.score_samples(matrix)
    return {"status": "research_unvalidated", "compressor_family": artifact["compressor_family"],
        "operating_condition": artifact["operating_condition"],
        "anomaly_candidate": bool(np.any(scores >= detector.threshold)),
        "max_deviation_score": float(np.max(scores)), "threshold": detector.threshold,
        "message": "Deviation screening only; not a fault diagnosis or validated alarm."}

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
