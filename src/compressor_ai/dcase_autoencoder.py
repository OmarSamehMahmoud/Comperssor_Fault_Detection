"""DCASE-style log-mel autoencoder for healthy-only acoustic anomaly screening.

This is an independently implemented research baseline inspired by the published
DCASE Task 2 recipe; it is not a verbatim port of the organizers' repository.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import stft

SAMPLE_RATE = 16_000
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
CONTEXT_FRAMES = 5
INPUT_DIM = N_MELS * CONTEXT_FRAMES


def _hz_to_mel(value: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(value) / 700.0)


def _mel_to_hz(value: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (value / 2595.0) - 1.0)


def mel_filterbank(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Create a triangular Slaney-style mel bank over the positive FFT bins."""
    mel_points = np.linspace(_hz_to_mel(0.0), _hz_to_mel(sample_rate / 2), N_MELS + 2)
    hz_points = _mel_to_hz(mel_points)
    fft_freqs = np.fft.rfftfreq(N_FFT, d=1.0 / sample_rate)
    bank = np.zeros((N_MELS, fft_freqs.size), dtype=np.float64)
    for index in range(N_MELS):
        left, center, right = hz_points[index : index + 3]
        bank[index] = np.maximum(
            0.0,
            np.minimum(
                (fft_freqs - left) / max(center - left, 1e-12),
                (right - fft_freqs) / max(right - center, 1e-12),
            ),
        )
    return bank


def log_mel_frames(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Convert mono audio into [time, 128] log-mel power frames."""
    if sample_rate != SAMPLE_RATE:
        import math

        from scipy.signal import resample_poly

        divisor = math.gcd(sample_rate, SAMPLE_RATE)
        samples = resample_poly(
            samples, SAMPLE_RATE // divisor, sample_rate // divisor
        )
    _, _, spectrum = stft(
        np.asarray(samples, dtype=np.float64),
        fs=SAMPLE_RATE,
        nperseg=N_FFT,
        noverlap=N_FFT - HOP_LENGTH,
        nfft=N_FFT,
        boundary="zeros",
        padded=True,
    )
    power = np.square(np.abs(spectrum))
    mel_power = power.T @ mel_filterbank().T
    return np.log(np.maximum(mel_power, 1e-10)).astype(np.float32)


def context_windows(frames: np.ndarray) -> np.ndarray:
    """Concatenate five adjacent mel frames into each 640-D context vector."""
    if frames.ndim != 2 or frames.shape[1] != N_MELS:
        raise ValueError(f"Expected [time, {N_MELS}] log-mel frames")
    if frames.shape[0] < CONTEXT_FRAMES:
        raise ValueError("Audio is too short for a five-frame context window")
    windows = np.lib.stride_tricks.sliding_window_view(
        frames, CONTEXT_FRAMES, axis=0
    )
    return np.ascontiguousarray(windows.transpose(0, 2, 1).reshape(-1, INPUT_DIM))


@dataclass(frozen=True)
class AETrainingConfig:
    epochs: int = 30
    batch_size: int = 256
    learning_rate: float = 1e-3
    seed: int = 13711
    max_windows_per_recording: int = 128


def _torch_components() -> tuple[Any, Any, Any]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as error:
        raise RuntimeError(
            "Install the research extra: python -m pip install -e '.[research]'"
        ) from error
    return torch, nn, (DataLoader, TensorDataset)


def train_autoencoder(
    windows: np.ndarray, config: AETrainingConfig = AETrainingConfig()
) -> tuple[Any, dict[str, Any]]:
    """Train the DCASE-shaped 640-128-128-8-128-128-640 MLP autoencoder."""
    torch, nn, loaders = _torch_components()
    DataLoader, TensorDataset = loaders
    if windows.ndim != 2 or windows.shape[1] != INPUT_DIM or windows.shape[0] < 2:
        raise ValueError(f"Training windows must have shape [N, {INPUT_DIM}]")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    class AutoEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(INPUT_DIM, 128), nn.ReLU(),
                nn.Linear(128, 128), nn.ReLU(),
                nn.Linear(128, 8),
            )
            self.decoder = nn.Sequential(
                nn.Linear(8, 128), nn.ReLU(),
                nn.Linear(128, 128), nn.ReLU(),
                nn.Linear(128, INPUT_DIM),
            )

        def forward(self, values: Any) -> Any:
            return self.decoder(self.encoder(values))

    model = AutoEncoder()
    dataset = TensorDataset(torch.from_numpy(windows.astype(np.float32)))
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=0.01
    )
    history: list[float] = []
    for _ in range(config.epochs):
        model.train()
        total = 0.0
        count = 0
        for (batch,) in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * batch.shape[0]
            count += batch.shape[0]
        history.append(total / count)
    model.eval()
    return model, {
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "seed": config.seed,
        "training_windows": int(windows.shape[0]),
        "loss_history": history,
        "architecture": [INPUT_DIM, 128, 128, 8, 128, 128, INPUT_DIM],
    }


def reconstruction_score(model: Any, windows: np.ndarray, batch_size: int = 512) -> float:
    """Return mean per-window reconstruction MSE for one recording."""
    torch, _, _ = _torch_components()
    model.eval()
    values = torch.from_numpy(windows.astype(np.float32))
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            batch = values[start : start + batch_size]
            errors = torch.mean(torch.square(model(batch) - batch), dim=1)
            scores.append(errors.numpy())
    return float(np.mean(np.concatenate(scores)))


def residual_covariance_precision(
    residual_windows: np.ndarray, ridge: float = 1e-4
) -> np.ndarray:
    """Estimate a regularized 5x5 covariance precision from 640-D AE residuals."""
    if residual_windows.ndim != 2 or residual_windows.shape[1] != INPUT_DIM:
        raise ValueError(f"Residual windows must have shape [N, {INPUT_DIM}]")
    if residual_windows.shape[0] < 2:
        raise ValueError("At least two residual windows are required")
    residuals = residual_windows.reshape(
        -1, CONTEXT_FRAMES, N_MELS
    ).transpose(0, 2, 1)
    vectors = residuals.reshape(-1, CONTEXT_FRAMES)
    covariance = np.cov(vectors, rowvar=False, ddof=1)
    scale = max(float(np.trace(covariance) / CONTEXT_FRAMES), 1e-8)
    covariance = covariance + np.eye(CONTEXT_FRAMES) * scale * ridge
    return np.linalg.pinv(covariance, hermitian=True).astype(np.float64)


def mahalanobis_scores_from_residuals(
    residual_windows: np.ndarray, precision: np.ndarray
) -> np.ndarray:
    """Return one mean temporal Mahalanobis score for each 640-D context."""
    if residual_windows.ndim != 2 or residual_windows.shape[1] != INPUT_DIM:
        raise ValueError(f"Residual windows must have shape [N, {INPUT_DIM}]")
    if precision.shape != (CONTEXT_FRAMES, CONTEXT_FRAMES):
        raise ValueError(
            f"Precision must have shape [{CONTEXT_FRAMES}, {CONTEXT_FRAMES}]"
        )
    residuals = residual_windows.reshape(
        -1, CONTEXT_FRAMES, N_MELS
    ).transpose(0, 2, 1)
    per_mel = np.einsum(
        "nfi,ij,nfj->nf", residuals, precision, residuals, optimize=True
    )
    return np.maximum(np.mean(per_mel, axis=1), 0.0)


def fit_model_residual_precision(
    model: Any,
    windows: np.ndarray,
    batch_size: int = 512,
    ridge: float = 1e-4,
) -> np.ndarray:
    """Fit a temporal residual precision matrix without storing all residuals."""
    torch, _, _ = _torch_components()
    if windows.ndim != 2 or windows.shape[1] != INPUT_DIM or len(windows) < 2:
        raise ValueError(f"Windows must have shape [N, {INPUT_DIM}] with N >= 2")
    model.eval()
    count = 0
    total = np.zeros(CONTEXT_FRAMES, dtype=np.float64)
    cross = np.zeros((CONTEXT_FRAMES, CONTEXT_FRAMES), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(
                windows[start : start + batch_size].astype(np.float32)
            )
            residual = (batch - model(batch)).cpu().numpy()
            vectors = (
                residual.reshape(-1, CONTEXT_FRAMES, N_MELS)
                .transpose(0, 2, 1)
                .reshape(-1, CONTEXT_FRAMES)
                .astype(np.float64)
            )
            count += len(vectors)
            total += np.sum(vectors, axis=0)
            cross += vectors.T @ vectors
    covariance = (cross - np.outer(total, total) / count) / max(count - 1, 1)
    covariance = (covariance + covariance.T) * 0.5
    scale = max(float(np.trace(covariance) / CONTEXT_FRAMES), 1e-8)
    covariance += np.eye(CONTEXT_FRAMES) * scale * ridge
    return np.linalg.pinv(covariance, hermitian=True)


def model_mahalanobis_scores(
    model: Any,
    windows: np.ndarray,
    precision: np.ndarray,
    batch_size: int = 512,
) -> np.ndarray:
    """Score each context window using a fitted temporal residual precision."""
    torch, _, _ = _torch_components()
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(
                windows[start : start + batch_size].astype(np.float32)
            )
            residual = (batch - model(batch)).cpu().numpy()
            outputs.append(mahalanobis_scores_from_residuals(residual, precision))
    return np.concatenate(outputs)


def selective_mahalanobis_recording_score(
    model: Any,
    windows: np.ndarray,
    source_precision: np.ndarray,
    target_precision: np.ndarray,
) -> float:
    """Use the lower recording-level score from source/target residual models."""
    source = float(
        np.mean(model_mahalanobis_scores(model, windows, source_precision))
    )
    target = float(
        np.mean(model_mahalanobis_scores(model, windows, target_precision))
    )
    return min(source, target)


def windows_from_recordings(
    recordings: list[Path],
    max_windows_per_recording: int = 128,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build training windows with deterministic per-recording subsampling."""
    import soundfile as sf

    all_windows: list[np.ndarray] = []
    domains: dict[str, list[np.ndarray]] = {"source": [], "target": []}
    for path in recordings:
        samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        mono = np.mean(samples, axis=1)
        windows = context_windows(log_mel_frames(mono, sample_rate))
        if len(windows) > max_windows_per_recording:
            indices = np.linspace(
                0, len(windows) - 1, max_windows_per_recording, dtype=int
            )
            windows = windows[indices]
        all_windows.append(windows)
        domain = "target" if "target" in path.as_posix().casefold() else "source"
        domains[domain].append(windows)
    if not all_windows:
        raise ValueError("No training recordings were supplied")
    domain_arrays = {
        name: np.concatenate(values) if values else np.empty((0, INPUT_DIM), np.float32)
        for name, values in domains.items()
    }
    return np.concatenate(all_windows), domain_arrays
