from app.ml.predict import calibrate_probabilities_for_injury_context, calibrate_probabilities_for_power_gap, predict_result_label


def test_predict_result_label_uses_draw_threshold_rule() -> None:
    probabilities = {"H": 0.36, "D": 0.29, "A": 0.35}
    rule = {"draw_min_prob": 0.26, "home_away_prob_diff_threshold": 0.05}

    assert predict_result_label(probabilities, rule) == "D"


def test_predict_result_label_falls_back_to_argmax() -> None:
    probabilities = {"H": 0.36, "D": 0.29, "A": 0.35}

    assert predict_result_label(probabilities) == "H"


def test_power_gap_calibration_boosts_clear_favorite() -> None:
    probabilities = calibrate_probabilities_for_power_gap(
        {"H": 0.43, "D": 0.27, "A": 0.30},
        {"clubelo_rating_diff": 396.0, "clubelo_power_diff": 29.0},
    )

    assert probabilities["H"] > 0.58
    assert probabilities["A"] < 0.20
    assert abs(sum(probabilities.values()) - 1.0) < 1e-9


def test_power_gap_calibration_uses_moderate_clubelo_edge() -> None:
    probabilities = calibrate_probabilities_for_power_gap(
        {"H": 0.39, "D": 0.29, "A": 0.32},
        {"clubelo_rating_diff": 95.0, "clubelo_power_diff": 7.5},
    )

    assert probabilities["H"] > 0.39
    assert probabilities["A"] < 0.32
    assert abs(sum(probabilities.values()) - 1.0) < 1e-9


def test_injury_context_shifts_toward_healthier_team() -> None:
    probabilities = calibrate_probabilities_for_injury_context(
        {"H": 0.40, "D": 0.28, "A": 0.32},
        {"home_injury_penalty": 0.02, "away_injury_penalty": 0.18},
    )

    assert probabilities["H"] > 0.40
    assert probabilities["A"] < 0.32
    assert abs(sum(probabilities.values()) - 1.0) < 1e-9
