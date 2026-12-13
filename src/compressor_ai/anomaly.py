"""Robust healthy-reference anomaly scoring using interpretable statistics.

This is a research baseline, not a validated compressor fault classifier. An
outlier means "different from the fitted reference", not "mechanical fault".
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AnomalyResult:
    """Frame-level result without an inferred fault name."""

    status: str
    anomaly_score: float
    threshold: float
    flagged_features: tuple[str, ...]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RobustBaselineDetector:
    """Median/MAD detector; fit on representative reference/healthy recordings."""

    threshold: float = 4.5
    epsilon: float = 1e-8
    median_: NDArray[np.float64] | None = None
    scale_: NDArray[np.float64] | None = None
    feature_names_: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("threshold must be a positive finite number")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be a positive finite number")

    @staticmethod
    def _as_matrix(features: NDArray[np.generic]) -> NDArray[np.float64]:
        data = np.asarray(features, dtype=np.float64)
        if data.ndim == 1:
            data = data[np.newaxis, :]
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
            raise ValueError("features must be a non-empty 2D matrix")
        if not np.all(np.isfinite(data)):
            raise ValueError("features must contain only finite values")
        return data

    def fit(
        self,
        features: NDArray[np.generic],
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> RobustBaselineDetector:
        """Fit robust feature statistics using reference data only."""
        data = self._as_matrix(features)
        if data.shape[0] < 2:
            raise ValueError("at least two reference rows are required")
        if feature_names is not None:
            names = tuple(str(name).strip() for name in feature_names)
            if len(names) != data.shape[1] or any(not name for name in names):
                raise ValueError("feature_names must match the feature columns")
            if len(set(names)) != len(names):
                raise ValueError("feature_names must be unique")
            self.feature_names_ = names
        else:
            self.feature_names_ = tuple(f"feature_{i}" for i in range(data.shape[1]))

        median = np.median(data, axis=0)
        mad_scale = 1.4826 * np.median(np.abs(data - median), axis=0)
        q25, q75 = np.quantile(data, [0.25, 0.75], axis=0)
        iqr_scale = (q75 - q25) / 1.349
        std_scale = np.std(data, axis=0, ddof=1)
        scale = np.where(mad_scale > self.epsilon, mad_scale, iqr_scale)
        scale = np.where(scale > self.epsilon, scale, std_scale)
        self.median_ = median.astype(np.float64)
        self.scale_ = np.maximum(scale, self.epsilon).astype(np.float64)
        return self

    def _check_fitted(self) -> None:
        if self.median_ is None or self.scale_ is None:
            raise RuntimeError("detector must be fitted before scoring")

    def score_samples(self, features: NDArray[np.generic]) -> NDArray[np.float64]:
        """Return maximum absolute robust z-score for each frame."""
        self._check_fitted()
        data = self._as_matrix(features)
        assert self.median_ is not None and self.scale_ is not None
        if data.shape[1] != self.median_.shape[0]:
            raise ValueError("feature dimensions do not match fitted baseline")
        deviations = np.abs((data - self.median_) / self.scale_)
        return np.max(deviations, axis=1).astype(np.float64)

    def predict(self, features: NDArray[np.generic]) -> NDArray[np.bool_]:
        """Backward-compatible boolean anomaly prediction."""
        return self.score_samples(features) >= self.threshold

    def analyze(self, features: NDArray[np.generic]) -> list[AnomalyResult]:
        """Return conservative labels and the features contributing to each score."""
        self._check_fitted()
        data = self._as_matrix(features)
        assert self.median_ is not None and self.scale_ is not None
        if data.shape[1] != self.median_.shape[0]:
            raise ValueError("feature dimensions do not match fitted baseline")
        names = self.feature_names_ or tuple(
            f"feature_{i}" for i in range(data.shape[1])
        )
        scores = self.score_samples(data)
        output: list[AnomalyResult] = []
        for row, score in zip(data, scores, strict=True):
            deviations = np.abs((row - self.median_) / self.scale_)
            flagged = tuple(names[i] for i in np.flatnonzero(deviations >= self.threshold))
            is_anomaly = bool(score >= self.threshold)
            output.append(
                AnomalyResult(
                    status="unknown_abnormal" if is_anomaly else "within_baseline",
                    anomaly_score=float(score),
                    threshold=float(self.threshold),
                    flagged_features=flagged,
                    message=(
                        "Different from the reference baseline; inspect audio quality, "
                        "machine speed/load, microphone setup, and ambient noise."
                        if is_anomaly
                        else "No strong deviation from the supplied reference baseline."
                    ),
                )
            )
        return output

    def to_dict(self) -> dict[str, Any]:
        self._check_fitted()
        assert self.median_ is not None and self.scale_ is not None
        return {
            "format_version": 1,
            "model_type": "robust_median_mad_baseline",
            "threshold": float(self.threshold),
            "epsilon": float(self.epsilon),
            "feature_names": list(self.feature_names_ or ()),
            "median": self.median_.tolist(),
            "scale": self.scale_.tolist(),
            "limitations": [
                "not a validated fault classifier",
                "does not identify mechanical fault types",
                "may react to speed, load, microphone, mounting, or ambient-noise changes",
                "must be evaluated on machine/session-disjoint recordings",
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RobustBaselineDetector:
        if payload.get("format_version") != 1:
            raise ValueError("unsupported model format_version")
        if payload.get("model_type") != "robust_median_mad_baseline":
            raise ValueError("unsupported model_type")
        model = cls(
            threshold=float(payload["threshold"]),
            epsilon=float(payload["epsilon"]),
        )
        median = np.asarray(payload["median"], dtype=np.float64)
        scale = np.asarray(payload["scale"], dtype=np.float64)
        names = tuple(str(name) for name in payload["feature_names"])
        if median.ndim != 1 or scale.shape != median.shape or len(names) != median.size:
            raise ValueError("invalid model feature dimensions")
        if not np.all(np.isfinite(median)) or not np.all(np.isfinite(scale)):
            raise ValueError("model parameters must be finite")
        if np.any(scale <= 0):
            raise ValueError("model scales must be positive")
        model.median_ = median
        model.scale_ = scale
        model.feature_names_ = names
        return model

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> RobustBaselineDetector:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("model file must contain a JSON object")
        return cls.from_dict(payload)
