import numpy as np
import pytest

from compressor_ai.dcase_autoencoder import (
    CONTEXT_FRAMES,
    INPUT_DIM,
    N_MELS,
    context_windows,
    log_mel_frames,
    mel_filterbank,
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
