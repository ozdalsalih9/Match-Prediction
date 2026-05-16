from app.ml.poisson import (
    adjust_expected_goals_for_power_gap,
    blended_outcome_targets,
    calibrate_expected_goals_for_power_gap,
    clamp_expected_goals,
    estimate_dixon_coles_rho,
    poisson_probability,
    predict_score_probabilities,
    recency_weight,
    result_probabilities_from_expected_goals,
    score_probability_matrix,
    select_display_scores,
    weighted_average,
)


def test_poisson_probability_is_positive() -> None:
    assert poisson_probability(1.4, 2) > 0


def test_poisson_probability_handles_tiny_lambda() -> None:
    assert poisson_probability(0.0, 0) > 0


def test_result_probabilities_follow_expected_goal_advantage() -> None:
    home, draw, away = result_probabilities_from_expected_goals(0.8, 1.8)

    assert away > home
    assert draw > 0


def test_adjust_expected_goals_reflects_large_home_power_gap() -> None:
    home_xg, away_xg = adjust_expected_goals_for_power_gap(
        1.4,
        1.1,
        {"clubelo_rating_diff": 450.0, "clubelo_power_diff": 35.0},
    )

    assert home_xg > 1.9
    assert away_xg < 1.0


def test_score_model_expected_goals_are_power_calibrated_for_large_gap() -> None:
    home_xg, away_xg, calibrated = calibrate_expected_goals_for_power_gap(
        1.83,
        1.48,
        {"clubelo_rating_diff": 396.0, "clubelo_power_diff": 29.0},
    )

    assert calibrated is True
    assert home_xg - away_xg > 0.9
    assert away_xg < 1.15


def test_blended_outcome_targets_keep_poisson_shape() -> None:
    targets = blended_outcome_targets(
        {"H": 0.67, "D": 0.18, "A": 0.15},
        {"H": 0.59, "D": 0.23, "A": 0.18},
    )

    assert targets["H"] > targets["D"]
    assert targets["D"] < 0.21


def test_score_probability_matrix_is_normalized() -> None:
    scores = score_probability_matrix(1.4, 1.1, max_goals=8, rho=-0.08)

    assert abs(sum(score.probability for score in scores) - 1.0) < 1e-9


def test_dixon_coles_negative_rho_lifts_low_draw_scores() -> None:
    baseline = {(score.home_goals, score.away_goals): score.probability for score in score_probability_matrix(1.1, 1.0)}
    adjusted = {
        (score.home_goals, score.away_goals): score.probability
        for score in score_probability_matrix(1.1, 1.0, rho=-0.08)
    }

    assert adjusted[(0, 0)] > baseline[(0, 0)]
    assert adjusted[(1, 1)] > baseline[(1, 1)]


def test_expected_goals_are_clamped() -> None:
    assert clamp_expected_goals(-1.0) == 0.05
    assert clamp_expected_goals(9.0) == 5.0


def test_recency_weight_halves_at_half_life() -> None:
    from datetime import date, timedelta

    today = date(2026, 5, 12)

    assert recency_weight(today - timedelta(days=365), today, half_life_days=365) == 0.5


def test_weighted_average_uses_fallback_for_empty_values() -> None:
    assert weighted_average([], 1.25) == 1.25
    assert weighted_average([(1.0, 1.0), (3.0, 1.0)], 0.0) == 2.0


def test_dixon_coles_rho_fallback_without_db() -> None:
    assert estimate_dixon_coles_rho(None, 1, 2) == -0.04


def test_score_model_expected_goals_are_used(monkeypatch) -> None:
    class DummyModel:
        def __init__(self, value: float) -> None:
            self.value = value

        def predict(self, vector):
            return [self.value]

    monkeypatch.setattr(
        "app.ml.poisson.load_score_model",
        lambda: {
            "home_goal_model": DummyModel(1.7),
            "away_goal_model": DummyModel(0.8),
            "feature_columns": ["elo_diff"],
            "rho": -0.1,
            "score_method": "test_score_model",
        },
    )

    result = predict_score_probabilities(
        None,
        1,
        2,
        features={"elo_diff": 100.0},
    )

    assert result.score_model_available is True
    assert result.score_method == "test_score_model"
    assert result.expected_home_goals == 1.7
    assert result.expected_away_goals == 0.8


def test_display_scores_include_meaningful_draw_representative_for_balanced_match() -> None:
    scores = [
        *score_probability_matrix(1.3, 1.1, rho=0.0),
    ]

    selected = select_display_scores(scores, {"H": 0.44, "D": 0.27, "A": 0.29}, limit=5)
    outcomes = {("H" if score.home_goals > score.away_goals else "A" if score.away_goals > score.home_goals else "D") for score in selected}

    assert "D" in outcomes
    assert len(selected) == 5


def test_display_scores_prioritize_favorite_outcome_for_clear_mismatch() -> None:
    scores = [
        *score_probability_matrix(2.05, 1.06, rho=-0.08),
    ]

    selected = select_display_scores(scores, {"H": 0.64, "D": 0.22, "A": 0.14}, limit=5)

    assert selected[0].home_goals > selected[0].away_goals
    assert sum(1 for score in selected if score.home_goals > score.away_goals) >= 4


def test_display_scores_start_with_model_outcome_when_non_draw_edge_exists() -> None:
    scores = [
        *score_probability_matrix(1.25, 1.18, rho=-0.08),
    ]

    selected = select_display_scores(scores, {"H": 0.39, "D": 0.30, "A": 0.31}, limit=5)

    assert selected[0].home_goals > selected[0].away_goals
