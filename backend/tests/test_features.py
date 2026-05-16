from collections import deque
from datetime import date

from app.ml.features import FEATURE_COLUMNS, TeamMatchSnapshot, enrich_clubelo_derived_features, points_for, summarize_form


def test_points_for_result() -> None:
    assert points_for("H", is_home=True) == 3
    assert points_for("H", is_home=False) == 0
    assert points_for("D", is_home=True) == 1
    assert points_for("A", is_home=False) == 3


def test_summarize_form() -> None:
    history = deque(
        [
            TeamMatchSnapshot(3, 2, 0, True, date(2024, 1, 1)),
            TeamMatchSnapshot(1, 1, 1, False, date(2024, 1, 8)),
        ],
        maxlen=5,
    )

    assert summarize_form(history) == (4.0, 3.0, 1.0, 0.5)


def test_enhanced_feature_columns_include_poisson_and_draw_signals() -> None:
    assert "poisson_draw_prob" in FEATURE_COLUMNS
    assert "poisson_draw_probability" in FEATURE_COLUMNS
    assert "poisson_expected_home_goals" in FEATURE_COLUMNS
    assert "elo_abs_diff" in FEATURE_COLUMNS
    assert "expected_goal_diff_abs" in FEATURE_COLUMNS
    assert "home_last6_points" in FEATURE_COLUMNS
    assert "away_last9_draw_pct" in FEATURE_COLUMNS
    assert "home_venue_win_pct" in FEATURE_COLUMNS
    assert "home_attack_rating" in FEATURE_COLUMNS
    assert "home_clubelo_rating" in FEATURE_COLUMNS
    assert "clubelo_expected_home_prob" in FEATURE_COLUMNS
    assert "home_injury_penalty" in FEATURE_COLUMNS
    assert "injury_impact_diff" in FEATURE_COLUMNS


def test_clubelo_derived_features_turn_rating_gap_into_probabilities() -> None:
    row = {"clubelo_rating_diff": 180.0, "clubelo_power_diff": 16.0, "elo_diff": 120.0}

    enrich_clubelo_derived_features(row)

    assert row["clubelo_expected_home_prob"] > row["clubelo_expected_away_prob"]
    assert 0.0 < row["clubelo_expected_draw_prob"] < 0.35
    assert row["clubelo_elo_consensus_diff"] > 0.0
