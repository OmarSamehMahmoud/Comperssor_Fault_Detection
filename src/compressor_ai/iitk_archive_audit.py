"""Audit the official IITK compressor archive before any training use."""
from __future__ import annotations

import hashlib
import io
import json
import wave
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

EXPECTED_CLASSES = {
    "Healthy", "LIV", "LOV", "NRV", "Piston", "Flywheel", "Riderbelt", "Bearing"
}


def audit_iitk_archive(
    archive_path: str | Path, *, expected_per_class: int = 225
) -> dict[str, Any]:
    """Inspect archive license, class counts, and every WAV header."""
    archive = Path(archive_path)
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if expected_per_class < 1:
        raise ValueError("expected_per_class must be positive")

    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        license_names = [
            name for name in names
            if Path(name).name.casefold() == "license.txt"
        ]
        if len(license_names) != 1:
            raise ValueError(
                f"Expected exactly one license.txt, found {len(license_names)}"
            )
        license_text = bundle.read(license_names[0]).decode("utf-8-sig").strip()
        if not license_text:
            raise ValueError("Archive license.txt is empty")

        wav_names = [
            name for name in names
            if name.casefold().endswith(".wav") and not name.endswith("/")
        ]
        counts: Counter[str] = Counter()
        metadata_counts: Counter[tuple[int, int, int, int]] = Counter()
        corrupt_files = []
        for name in wav_names:
            parts = Path(name).parts
            class_name = next(
                (part for part in parts if part in EXPECTED_CLASSES), None
            )
            if class_name is None:
                raise ValueError(f"WAV file has no recognized class folder: {name}")
            counts[class_name] += 1
            try:
                with bundle.open(name) as audio_stream, wave.open(
                    io.BytesIO(audio_stream.read()), "rb"
                ) as wav:
                        metadata = (
                            wav.getframerate(),
                            wav.getnchannels(),
                            wav.getnframes(),
                            wav.getsampwidth(),
                        )
                        if wav.getcomptype() != "NONE":
                            raise ValueError("compressed WAV encoding is not supported")
                        metadata_counts[metadata] += 1
            except (wave.Error, EOFError, OSError) as exc:
                corrupt_files.append({"path": name, "error": str(exc)})

    missing = sorted(EXPECTED_CLASSES - set(counts))
    unexpected = sorted(set(counts) - EXPECTED_CLASSES)
    wrong_counts = {
        label: count for label, count in sorted(counts.items())
        if count != expected_per_class
    }
    return {
        "archive": archive.name,
        "archive_sha256": digest.hexdigest(),
        "license_path": license_names[0],
        "license_text": license_text,
        "wav_count": len(wav_names),
        "class_counts": dict(sorted(counts.items())),
        "missing_classes": missing,
        "unexpected_classes": unexpected,
        "wrong_class_counts": wrong_counts,
        "audio_metadata_counts": [
            {
                "sample_rate_hz": key[0],
                "channels": key[1],
                "frames": key[2],
                "sample_width_bytes": key[3],
                "files": count,
                "duration_seconds": key[2] / key[0] if key[0] else None,
            }
            for key, count in sorted(metadata_counts.items())
        ],
        "corrupt_files": corrupt_files,
        "ready_for_training": (
            not missing and not unexpected and not wrong_counts
            and not corrupt_files and len(metadata_counts) == 1
            and len(wav_names) == expected_per_class * len(EXPECTED_CLASSES)
        ),
        "training_gate": (
            "Archive structure and WAV headers only. Review the exact license text "
            "and establish a leakage-aware evaluation protocol before training."
        ),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--expected-per-class", type=int, default=225)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_iitk_archive(
        args.archive, expected_per_class=args.expected_per_class
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
