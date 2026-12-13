import numpy as np
import pytest

from compressor_ai.dcase_autoencoder import (
    CONTEXT_FRAMES,
    INPUT_DIM,
    N_MELS,
    context_windows,
    log_mel_frames,
    mahalanobis_scores_from_residuals,
    mel_filterbank,
    residual_covariance_precision,
)


def test_mel_filterbank_has_expected_shape_and_nonnegative_weights():
    bank = mel_filterbank()
    assert bank.shape == (N_MELS, 513)
    assert np.all(bank >= 0)
    assert np.all(np.sum(bank, axis=1) > 0)


def test_log_mel_frames_and_context_windows_have_expected_dimensions():
    samples = np.random.default_rng(7).normal(0, 0.1, 16_000).astype(np.float32)
    frames = log_mel_frames(samples, 16_000)
    windows = context_windows(frames)
    assert frames.ndim == 2
    assert frames.shape[1] == N_MELS
    assert windows.shape == (frames.shape[0] - CONTEXT_FRAMES + 1, INPUT_DIM)


def test_context_windows_rejects_short_and_malformed_input():
    with pytest.raises(ValueError, match="too short"):
        context_windows(np.zeros((CONTEXT_FRAMES - 1, N_MELS), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected"):
        context_windows(np.zeros((CONTEXT_FRAMES, N_MELS - 1), dtype=np.float32))


def test_log_mel_resamples_non_16khz_audio():
    samples = np.zeros(8_000, dtype=np.float32)
    frames = log_mel_frames(samples, 8_000)
    assert frames.shape[1] == N_MELS
    assert np.all(np.isfinite(frames))



def test_selective_mahalanobis_precision_and_scores_are_finite():
    residuals = np.random.default_rng(19).normal(size=(24, INPUT_DIM)).astype(
        np.float32
    )
    precision = residual_covariance_precision(residuals)
    scores = mahalanobis_scores_from_residuals(residuals, precision)
    assert precision.shape == (CONTEXT_FRAMES, CONTEXT_FRAMES)
    assert np.all(np.isfinite(precision))
    assert np.allclose(precision, precision.T)
    assert scores.shape == (24,)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0)


def test_selective_mahalanobis_rejects_invalid_shapes():
    with pytest.raises(ValueError, match="Residual windows"):
        residual_covariance_precision(np.zeros((4, INPUT_DIM - 1)))
    with pytest.raises(ValueError, match="Precision"):
        mahalanobis_scores_from_residuals(
            np.zeros((4, INPUT_DIM)), np.eye(CONTEXT_FRAMES - 1)
        )
