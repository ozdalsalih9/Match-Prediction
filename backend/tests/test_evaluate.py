import numpy as np

from app.ml.evaluate import evaluate_classifier


def test_evaluate_classifier_reports_draw_and_class_metrics() -> None:
    labels = ["H", "D", "A"]
    y_true = np.asarray(["H", "D", "A", "D"])
    probabilities = np.asarray(
        [
            [0.7, 0.2, 0.1],
            [0.2, 0.6, 0.2],
            [0.2, 0.2, 0.6],
            [0.4, 0.3, 0.3],
        ]
    )
    predictions = np.asarray(["H", "D", "A", "H"])

    metrics = evaluate_classifier(y_true, probabilities, predictions, labels)

    assert metrics["accuracy"] == 0.75
    assert metrics["macro_f1"] > 0.0
    assert metrics["weighted_f1"] > 0.0
    assert metrics["per_class"]["D"]["recall"] == 0.5
    assert metrics["draw_recall"] == 0.5
    assert metrics["rps"] >= 0.0
    assert set(metrics["per_class_brier_score"]) == {"H", "D", "A"}
    assert metrics["predicted_class_distribution"]["D"]["count"] == 1
    assert metrics["true_class_distribution"]["D"]["count"] == 2
    assert metrics["confusion_matrix"] == [[1, 0, 0], [1, 1, 0], [0, 0, 1]]
