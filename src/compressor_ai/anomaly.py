"""Robust healthy-baseline anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class RobustBaselineDetector:
    """Explainable median/MAD detector; fit only on representative healthy audio."""

    threshold: float = 4.5
    epsilon: float = 1e-9
    median_: NDArray[np.float64] | None = None
    scale_: NDArray[np.float64] | None = None

    def fit(self, features: NDArray[np.generic]) -> "RobustBaselineDetector":
        data = np.asarray(features, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 1:
            raise ValueError("features must be 2D with at least two rows and one column")
        if not np.all(np.isfinite(data)):
            raise ValueError("features must contain only finite values")
        if self.threshold <= 0:
            raise ValueError("threshold must be positive")
        self.median_ = np.median(data, axis=0)
        mad = np.median(np.abs(data - self.median_), axis=0)
        self.scale_ = np.maximum(1.4826 * mad, self.epsilon)
        return self

    def score_samples(self, features: NDArray[np.generic]) -> NDArray[np.float64]:
        if self.median_ is None or self.scale_ is None:
            raise RuntimeError("detector must be fitted before scoring")
        data = np.asarray(features, dtype=np.float64)
        if data.ndim == 1:
            data = data[np.newaxis, :]
        if data.ndim != 2 or data.shape[1] != self.median_.shape[0]:
            raise ValueError("feature dimensions do not match fitted baseline")
        if not np.all(np.isfinite(data)):
            raise ValueError("features must contain only finite values")
        deviations = np.abs((data - self.median_) / self.scale_)
        return np.max(deviations, axis=1)

    def predict(self, features: NDArray[np.generic]) -> NDArray[np.bool_]:
        return self.score_samples(features) >= self.threshold
