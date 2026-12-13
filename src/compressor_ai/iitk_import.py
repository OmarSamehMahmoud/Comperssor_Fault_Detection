"""Import the IIT Kanpur single-machine air-compressor health-state archive."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from compressor_ai.datasets import AUDIO_SUFFIXES, inspect_audio, sha256_file

SOURCE_URL = "https://www.iitk.ac.in/idea/datasets/index.html"
SOURCE_NAME = (
    'IIT Kanpur Air Compressor Health State Dataset; cite Verma et al., '
    '"Intelligent Condition Based Monitoring using Acoustic Signals for Air Compressors", '
    "IEEE Transactions on Reliability, 2016."
)
FOLDER_LABELS = {
    "healthy": ("healthy", None),
    "liv": ("fault", "leakage_inlet_valve"),
    "lov": ("fault", "leakage_outlet_valve"),
    "nrv": ("fault", "non_return_valve"),
    "piston": ("fault", "piston_ring"),
    "flywheel": ("fault", "flywheel"),
    "riderbelt": ("fault", "rider_belt"),
    "bearing": ("fault", "bearing"),
}


def build_iitk_manifest(
    dataset_root: str | Path,
    *,
    license_id: str,
    license_reviewed: bool = False,
    expected_per_class: int | None = 225,
) -> list[dict[str, Any]]:
    """Build a provenance-rich manifest from the published IITK folder layout.

    The archive's own license must be reviewed by the operator first. This
    importer deliberately does not infer or grant usage rights. The source
    describes one physical single-stage reciprocating compressor, so every
    sample receives the same machine ID; this dataset cannot support a
    machine-disjoint train/validation/test split on its own. Both the original
    50 kHz / 5 s form and the documented 16 kHz / 3.125 s resampled release
    are accepted; all other sample-rate/frame-count combinations are rejected.
    """
    root = Path(dataset_root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    if not license_reviewed:
        raise ValueError(
            "Review the archive's license.txt and pass license_reviewed=True "
            "before importing this dataset."
        )
    normalized_license = str(license_id).strip()
    if not normalized_license or normalized_license.upper().startswith("REPLACE_"):
        raise ValueError("license_id must be the exact reviewed license identifier")

    directories = {path.name.casefold(): path for path in root.iterdir() if path.is_dir()}
    records: list[dict[str, Any]] = []
    machine_id = "iitk-single-reciprocating-machine-001"

    for folder_key, (condition, fault_label) in FOLDER_LABELS.items():
        folder = directories.get(folder_key)
        if folder is None:
            raise FileNotFoundError(f"Required class folder is missing: {folder_key}")

        audio_files = sorted(
            path for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
        )
        if expected_per_class is not None and len(audio_files) != expected_per_class:
            raise ValueError(
                f"{folder.name}: expected {expected_per_class} audio files, "
                f"found {len(audio_files)}"
            )
        if not audio_files:
            raise ValueError(f"No supported audio files found in {folder}")

        for audio_path in audio_files:
            metadata = inspect_audio(audio_path)
            audio_signature = (metadata["sample_rate"], metadata["frames"])
            supported_signatures = {
                (16000, 50000),  # MathWorks 16 kHz resampled release
                (50000, 250000),  # Original 50 kHz recordings described in the source paper
            }
            if audio_signature not in supported_signatures:
                raise ValueError(
                    f"{audio_path}: unsupported audio signature {audio_signature}; "
                    "expected (16000 Hz, 50000 frames) or (50000 Hz, 250000 frames)"
                )
            if metadata["channels"] != 1:
                raise ValueError(
                    f"{audio_path}: expected mono audio, got {metadata['channels']} channels"
                )

            relative_path = audio_path.relative_to(root).as_posix()
            sample_id = f"iitk-{folder_key}-{audio_path.stem}"
            record: dict[str, Any] = {
                "sample_id": sample_id,
                "relative_path": relative_path,
                "dataset_id": "iitk_air_compressor_health_states",
                "compressor_family": "reciprocating",
                "compressor_type": "single-stage reciprocating air compressor",
                "manufacturer": None,
                "model": None,
                "machine_id": machine_id,
                "session_id": "session_provenance_not_published",
                "condition": condition,
                "fault_label": fault_label,
                "label_confidence": None,
                "label_evidence": (
                    "Source folder label; the IITK source states that fault conditions "
                    "were seeded on the compressor. Per-record inspection evidence is "
                    "not supplied in the public dataset description."
                ),
                "source": SOURCE_NAME,
                "source_url": SOURCE_URL,
                "license": normalized_license,
                "microphone": None,
                "microphone_distance_m": None,
                "operating_state": folder.name,
                "rpm": 1440,
                "load": None,
                "pressure": None,
                "sample_rate": metadata["sample_rate"],
                "sample_rate_is_unverified": False,
                "sample_rate_note": (
                    "This distributed 16 kHz / 3.125 s copy is resampled from the "
                    "original 50 kHz / 5 s acquisition with anti-alias filtering, as "
                    "documented by Roy et al. (2026). Use the actual 16 kHz rate for "
                    "analysis of this file; do not interpret it as the original capture rate."
                    if metadata["sample_rate"] == 16000 else None
                ),
                "channels": metadata["channels"],
                "duration_seconds": metadata["duration_seconds"],
                "sha256": sha256_file(audio_path),
                "split": None,
            }
            records.append(record)

    return records
