import numpy as np

from app.ml.train_score import evaluate_score_predictions


def test_score_evaluation_metrics_include_regression_and_score_hits() -> None:
    metrics = evaluate_score_predictions(
        np.asarray([2.0, 1.0, 0.0]),
        np.asarray([1.0, 1.0, 2.0]),
        np.asarray([1.8, 1.1, 0.4]),
        np.asarray([0.9, 0.8, 1.7]),
        rho=-0.08,
    )

    assert "overall_mae" in metrics
    assert "overall_rmse" in metrics
    assert "exact_score_accuracy" in metrics
    assert "top5_score_hit_rate" in metrics
    assert "outcome_brier_score" in metrics
    assert metrics["overall_mae"] >= 0.0
