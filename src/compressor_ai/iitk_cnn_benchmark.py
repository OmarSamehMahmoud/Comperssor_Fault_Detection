"""Compact CPU-only Log-Mel CNN benchmark for IITK compressor recordings."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import stft
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from compressor_ai.iitk_audio_benchmark import (
    CLASS_FOLDERS,
    HOP_LENGTH,
    MEL_BANDS,
    N_FFT,
    SAMPLE_COUNT,
    SAMPLE_RATE,
    _mel_filterbank,
)


class CompactLogMelCNN(nn.Module):
    """Small 2-D CNN intended for CPU inference from one mono microphone."""

    def __init__(self, class_count: int = 8) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.20),
            nn.Linear(64, class_count),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def extract_logmel_image(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Return a normalized 64 x time Log-Mel image from a mono recording."""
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
    mel_power = _mel_filterbank(sample_rate) @ np.square(np.abs(spectrum))
    log_mel = np.log10(np.maximum(mel_power, 1e-12)).astype(np.float32)
    mean = float(log_mel.mean())
    std = float(log_mel.std())
    return ((log_mel - mean) / max(std, 1e-6)).astype(np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_iitk_cnn_benchmark(
    dataset_root: str | Path,
    output_dir: str | Path,
    *,
    license_id: str,
    license_reviewed: bool = False,
    expected_per_class: int | None = 225,
    test_size: float = 0.20,
    seed: int = 42,
    epochs: int = 12,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Train a compact CPU CNN with the same SHA-256 grouped holdout protocol."""
    if not license_reviewed:
        raise ValueError("Review the official archive license before training")
    if not str(license_id).strip():
        raise ValueError("license_id must identify the reviewed archive license")
    if not 0.1 <= test_size <= 0.4:
        raise ValueError("test_size must be between 0.1 and 0.4")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    device = torch.device("cpu")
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
            features.append(extract_logmel_image(audio[:, 0], sample_rate))
            labels.append(label)
            hashes.append(_sha256(path))

    x = np.stack(features).astype(np.float32)
    classes = sorted(set(labels))
    class_to_index = {label: index for index, label in enumerate(classes)}
    y = np.asarray([class_to_index[label] for label in labels], dtype=np.int64)
    groups = np.asarray(hashes)
    group_labels: dict[str, set[int]] = {}
    for group, label in zip(groups, y, strict=True):
        group_labels.setdefault(str(group), set()).add(int(label))
    if any(len(values) > 1 for values in group_labels.values()):
        raise ValueError("Identical WAV content appears under conflicting labels")

    folds = max(2, round(1.0 / test_size))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    train_idx, test_idx = next(splitter.split(x, y, groups))
    if set(groups[train_idx]) & set(groups[test_idx]):
        raise RuntimeError("Exact duplicate audio content crossed the holdout split")

    x_train = torch.from_numpy(x[train_idx, None, :, :])
    x_test = torch.from_numpy(x[test_idx, None, :, :])
    y_train = torch.from_numpy(y[train_idx])
    y_test = y[test_idx]
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )

    model = CompactLogMelCNN(class_count=len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    started = time.perf_counter()
    history: list[dict[str, float]] = []
    model.train()
    for epoch in range(epochs):
        losses: list[float] = []
        correct = 0
        seen = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x.to(device))
            loss = loss_function(logits, batch_y.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            correct += int((logits.argmax(dim=1) == batch_y).sum())
            seen += int(batch_y.numel())
        history.append(
            {
                "epoch": float(epoch + 1),
                "train_loss": float(np.mean(losses)),
                "train_accuracy": float(correct / max(seen, 1)),
            }
        )
    training_seconds = time.perf_counter() - started

    model.eval()
    with torch.inference_mode():
        logits = model(x_test[:, None, :, :])
        predictions = logits.argmax(dim=1).cpu().numpy()
    latencies: list[float] = []
    with torch.inference_mode():
        for row in x_test[: min(50, len(x_test))]:
            tick = time.perf_counter_ns()
            model(row[None, None, :, :])
            latencies.append((time.perf_counter_ns() - tick) / 1_000_000.0)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model_path = destination / "iitk_logmel_cnn.pt"
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "classes": classes,
            "sample_rate_hz": SAMPLE_RATE,
            "sample_count": SAMPLE_COUNT,
            "mel_bands": MEL_BANDS,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "license_id": str(license_id),
            "architecture": "CompactLogMelCNN",
        },
        model_path,
    )
    report = {
        "status": "exploratory_within_machine_only",
        "dataset": "IITK single-stage reciprocating air compressor",
        "recording_count": int(y.size),
        "class_counts": dict(sorted(counts.items())),
        "sample_rate_hz": SAMPLE_RATE,
        "duration_seconds": SAMPLE_COUNT / SAMPLE_RATE,
        "input_shape": [1, MEL_BANDS, int(x.shape[2])],
        "device": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "split": {
            "method": "stratified group holdout by exact WAV SHA-256",
            "requested_test_size": test_size,
            "realized_test_size": float(test_idx.size / y.size),
            "unique_content_groups": int(np.unique(groups).size),
            "duplicate_recordings": int(y.size - np.unique(groups).size),
            "train_recordings": int(train_idx.size),
            "test_recordings": int(test_idx.size),
            "seed": seed,
        },
        "metrics": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro")),
            "training_seconds": float(training_seconds),
            "single_recording_inference_ms_median": float(np.median(latencies)),
            "model_size_bytes": int(model_path.stat().st_size),
            "confusion_matrix": __import__("sklearn.metrics", fromlist=["confusion_matrix"])
            .confusion_matrix(y_test, predictions, labels=np.arange(len(classes)))
            .astype(int)
            .tolist(),
        },
        "training_history": history,
        "model_file": model_path.name,
        "limitations": [
            "All recordings come from one physical compressor.",
            "Session IDs and microphone-position metadata are unavailable.",
            "Exact SHA-256 grouping does not detect near-duplicates or shared recording sessions.",
            "Do not claim performance on unseen machines, compressor families, or field installations.",
            "The seven fault labels are seeded states, not per-record teardown-confirmed diagnoses.",
            "CPU timing is measured on the CI host, not the user's laptop.",
        ],
        "citation": (
            "Verma et al. (2016), Intelligent Condition Based Monitoring using Acoustic "
            "Signals for Air Compressors, IEEE Transactions on Reliability, 65(1), 291-309."
        ),
    }
    (destination / "iitk_cnn_benchmark.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report
