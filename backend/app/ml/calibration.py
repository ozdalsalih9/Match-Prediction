"""Chronological probability calibration helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


def _logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


@dataclass
class SigmoidBinaryCalibrator:
    model: LogisticRegression | None
    fallback_probability: float

    @classmethod
    def fit(cls, y_true_binary: np.ndarray, probabilities: np.ndarray) -> "SigmoidBinaryCalibrator":
        y_true_binary = np.asarray(y_true_binary, dtype=int)
        probabilities = np.asarray(probabilities, dtype=float)
        fallback = float(np.mean(y_true_binary)) if len(y_true_binary) else 0.0
        if len(np.unique(y_true_binary)) < 2:
            return cls(model=None, fallback_probability=fallback)
        model = LogisticRegression(max_iter=1000)
        model.fit(_logit(probabilities), y_true_binary)
        return cls(model=model, fallback_probability=fallback)

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=float)
        if self.model is None:
            return np.full_like(probabilities, self.fallback_probability, dtype=float)
        return self.model.predict_proba(_logit(probabilities))[:, 1]


@dataclass
class SigmoidMulticlassCalibrator:
    labels: list[str]
    calibrators: dict[str, SigmoidBinaryCalibrator]

    @classmethod
    def fit(cls, y_true: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> "SigmoidMulticlassCalibrator":
        y_true = np.asarray(y_true)
        calibrators = {
            label: SigmoidBinaryCalibrator.fit((y_true == label).astype(int), probabilities[:, index])
            for index, label in enumerate(labels)
        }
        return cls(labels=list(labels), calibrators=calibrators)

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        calibrated = np.column_stack(
            [
                self.calibrators[label].transform(probabilities[:, index])
                for index, label in enumerate(self.labels)
            ]
        )
        row_sums = calibrated.sum(axis=1)
        row_sums[row_sums <= 0] = 1.0
        return calibrated / row_sums[:, None]
