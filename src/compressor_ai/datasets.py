"""Dataset manifest, audio inspection, checksums, and leakage-safe splitting."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import soundfile as sf

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
CONDITIONS = {"healthy", "fault", "unknown", "uncertain"}
SPLITS = {"train", "validation", "test"}


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    file_path = Path(path)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_audio(path: str | Path) -> dict[str, Any]:
    """Read audio metadata without decoding the complete recording."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    info = sf.info(str(file_path))
    if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
        raise ValueError(f"Invalid audio metadata: {file_path}")
    return {
        "duration_seconds": float(info.duration),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "frames": int(info.frames),
        "format": info.format,
        "subtype": info.subtype,
    }


def validate_record(\n    record: dict[str, Any],\n    *,\n    check_file: bool = False,\n    dataset_root: str | Path | None = None,\n) -> None:
    """Validate one manifest entry and optionally verify its referenced file."""
    required = (
        "sample_id",
        "relative_path",
        "dataset_id",
        "compressor_family",
        "machine_id",
        "session_id",
        "condition",
        "source",
        "license",
    )
    missing = [field for field in required if not str(record.get(field, "")).strip()]
    if missing:
        raise ValueError(f"Missing required manifest fields: {', '.join(missing)}")

    if record["condition"] not in CONDITIONS:
        raise ValueError(f"condition must be one of: {', '.join(sorted(CONDITIONS))}")
    if record["condition"] == "fault" and not str(record.get("fault_label", "")).strip():
        raise ValueError("fault_label is required when condition is 'fault'")

    relative_path = Path(str(record["relative_path"]))
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("relative_path must stay inside the dataset root")

    split = record.get("split")
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of: {', '.join(sorted(SPLITS))}")

    if check_file:
        if dataset_root is None:
            raise ValueError("dataset_root is required when check_file=True")
        resolved_root = Path(dataset_root).resolve()
        audio_path = (resolved_root / relative_path).resolve()
        if resolved_root not in audio_path.parents:
            raise ValueError("Audio path escapes the dataset root")
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        expected = record.get("sha256")
        if expected and sha256_file(audio_path) != expected:
            raise ValueError(f"SHA-256 mismatch for {relative_path}")


def load_manifest(\n    path: str | Path,\n    *,\n    dataset_root: str | Path | None = None,\n    verify_files: bool = False,\n) -> list[dict[str, Any]]:
    """Load and validate a JSON manifest containing a list of recording records."""
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise TypeError("Manifest root must be a JSON array")
    records = payload
    sample_ids: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("Every manifest item must be a JSON object")
        validate_record(record, check_file=verify_files, dataset_root=dataset_root)
        sample_id = str(record["sample_id"])
        if sample_id in sample_ids:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        sample_ids.add(sample_id)
    return records


def save_manifest(records: list[dict[str, Any]], path: str | Path) -> None:
    """Validate and write a stable, human-readable JSON manifest."""
    seen: set[str] = set()
    for record in records:
        validate_record(record)
        sample_id = str(record["sample_id"])
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        seen.add(sample_id)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(records, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def inspect_dataset(root: str | Path) -> dict[str, Any]:
    """Summarize supported audio files under a dataset directory."""
    dataset_root = Path(root)
    if not dataset_root.is_dir():
        raise NotADirectoryError(dataset_root)

    files = sorted(
        path for path in dataset_root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    )
    summaries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for path in files:
        try:
            metadata = inspect_audio(path)
            summaries.append(
                {
                    "relative_path": path.relative_to(dataset_root).as_posix(),
                    **metadata,
                }
            )
        except (RuntimeError, ValueError, OSError) as exc:
            errors.append(
                {
                    "relative_path": path.relative_to(dataset_root).as_posix(),
                    "error": str(exc),
                }
            )

    sample_rates = Counter(item["sample_rate"] for item in summaries)
    channels = Counter(item["channels"] for item in summaries)
    return {
        "root": str(dataset_root),
        "audio_files_found": len(files),
        "audio_files_read": len(summaries),
        "errors": errors,
        "total_duration_seconds": sum(item["duration_seconds"] for item in summaries),
        "sample_rate_counts": dict(sorted(sample_rates.items())),
        "channel_counts": dict(sorted(channels.items())),
        "recordings": summaries,
    }


def assign_group_splits(
    records: list[dict[str, Any]],
    *,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Assign whole physical machines to splits, preventing machine-level leakage.

    The default split is 70/15/15. Every split requires at least one distinct
    machine group. Records are copied; the input list is not modified.
    """
    split_ratios = ratios or {"train": 0.70, "validation": 0.15, "test": 0.15}
    if set(split_ratios) != SPLITS:
        raise ValueError("ratios must contain train, validation, and test")
    if any(value <= 0 for value in split_ratios.values()):
        raise ValueError("all split ratios must be positive")
    if abs(sum(split_ratios.values()) - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1")

    groups: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        validate_record(record)
        group_id = str(record["machine_id"]).strip()
        groups.setdefault(group_id, []).append(index)
    if len(groups) < 3:
        raise ValueError("At least three distinct machine_id groups are required")

    rng = random.Random(seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda item: len(item[1]), reverse=True)

    targets = {name: len(records) * ratio for name, ratio in split_ratios.items()}
    counts = {name: 0 for name in SPLITS}
    assignments: dict[str, str] = {}
    split_names = ("train", "validation", "test")

    for group_id, indices in group_items:
        available = [name for name in split_names if name not in assignments.values()]
        candidates = available if available else list(split_names)
        selected = max(candidates, key=lambda name: (targets[name] - counts[name], -split_names.index(name)))
        assignments[group_id] = selected
        counts[selected] += len(indices)

    output = []
    for record in records:
        copied = dict(record)
        copied["split"] = assignments[str(record["machine_id"]).strip()]
        output.append(copied)
    return output
