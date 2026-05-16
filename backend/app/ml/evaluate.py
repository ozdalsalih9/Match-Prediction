"""Model evaluation helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_recall_fscore_support


def ranked_probability_score(y_true, probabilities, labels: list[str]) -> float:
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    one_hot = np.zeros((len(y_true), len(labels)), dtype=float)
    label_index = {label: index for index, label in enumerate(labels)}
    for row_index, label in enumerate(y_true):
        one_hot[row_index, label_index[label]] = 1.0
    cumulative_probability = np.cumsum(probabilities, axis=1)
    cumulative_actual = np.cumsum(one_hot, axis=1)
    return float(np.mean(np.sum((cumulative_probability[:, :-1] - cumulative_actual[:, :-1]) ** 2, axis=1) / (len(labels) - 1)))


def class_distribution(values, labels: list[str]) -> dict[str, dict[str, float]]:
    values = np.asarray(values)
    total = len(values) or 1
    return {
        label: {
            "count": int(np.sum(values == label)),
            "rate": float(np.sum(values == label) / total),
        }
        for label in labels
    }


def evaluate_classifier(y_true, probabilities, predictions, labels: list[str]) -> dict[str, object]:
    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)
    one_hot = np.zeros((len(y_true), len(labels)), dtype=float)
    label_index = {label: index for index, label in enumerate(labels)}
    for row_index, label in enumerate(y_true):
        one_hot[row_index, label_index[label]] = 1.0
    class_brier_scores = {
        label: float(np.mean((probabilities[:, index] - one_hot[:, index]) ** 2))
        for index, label in enumerate(labels)
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=labels,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    }
    brier_score = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    draw_metrics = per_class.get("D", {"precision": 0.0, "recall": 0.0, "f1": 0.0})
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predictions, labels=labels, average="weighted", zero_division=0)),
        "per_class": per_class,
        "draw_precision": float(draw_metrics["precision"]),
        "draw_recall": float(draw_metrics["recall"]),
        "draw_f1": float(draw_metrics["f1"]),
        "log_loss": float(log_loss(y_true, probabilities, labels=labels)),
        "brier_score": brier_score,
        "rps": ranked_probability_score(y_true, probabilities, labels),
        "per_class_brier_score": class_brier_scores,
        "predicted_class_distribution": class_distribution(predictions, labels),
        "true_class_distribution": class_distribution(y_true, labels),
        "calibration": calibration_by_class(y_true, probabilities, labels),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=labels).tolist(),
    }


def calibration_by_class(y_true, probabilities, labels: list[str], bins: int = 10) -> dict[str, list[dict[str, float]]]:
    y_true = np.asarray(y_true)
    edges = np.linspace(0.0, 1.0, bins + 1)
    output: dict[str, list[dict[str, float]]] = {}
    for class_index, label in enumerate(labels):
        class_probs = probabilities[:, class_index]
        class_rows: list[dict[str, float]] = []
        for bin_index in range(bins):
            left = edges[bin_index]
            right = edges[bin_index + 1]
            if bin_index == bins - 1:
                mask = (class_probs >= left) & (class_probs <= right)
            else:
                mask = (class_probs >= left) & (class_probs < right)
            if not np.any(mask):
                continue
            class_rows.append(
                {
                    "probability_mean": float(np.mean(class_probs[mask])),
                    "observed_rate": float(np.mean(y_true[mask] == label)),
                    "count": int(np.sum(mask)),
                }
            )
        output[label] = class_rows
    return output
