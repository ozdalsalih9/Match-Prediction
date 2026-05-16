"""Match result prediction using a persisted scikit-learn model."""

from __future__ import annotations

import math

import numpy as np

from app.ml.model_store import load_model


def fallback_probabilities(features: dict[str, float]) -> dict[str, float]:
    elo_signal = max(min(features.get("elo_diff", 0.0) / 400.0, 1.5), -1.5)
    form_signal = (
        features.get("home_last5_points", 0.0)
        - features.get("away_last5_points", 0.0)
        + 5.0 * (features.get("home_win_rate_last5", 0.0) - features.get("away_win_rate_last5", 0.0))
    ) / 15.0
    home_score = math.exp(0.45 + elo_signal + form_signal)
    draw_score = math.exp(0.15 - abs(elo_signal) * 0.35)
    away_score = math.exp(0.45 - elo_signal - form_signal)
    total = home_score + draw_score + away_score
    return {"H": home_score / total, "D": draw_score / total, "A": away_score / total}


def _binary_positive_probability(model: object, vector: np.ndarray, positive_label: object) -> float:
    probabilities = model.predict_proba(vector)[0]
    proba_map = dict(zip(model.classes_, probabilities, strict=False))
    return float(proba_map.get(positive_label, 0.0))


def _normalize(mapped: dict[str, float]) -> dict[str, float]:
    total = sum(mapped.values()) or 1.0
    return {key: value / total for key, value in mapped.items()}


def calibrate_probabilities_for_power_gap(probabilities: dict[str, float], features: dict[str, float]) -> dict[str, float]:
    rating_diff = float(features.get("clubelo_rating_diff") or 0.0)
    power_diff = float(features.get("clubelo_power_diff") or 0.0)
    if abs(rating_diff) < 15.0 and abs(power_diff) < 1.0:
        return probabilities

    rating_expected_home = 1.0 / (1.0 + 10.0 ** (-rating_diff / 400.0))
    rating_expected_home = min(max(rating_expected_home, 0.08), 0.92)
    mismatch = min(max(abs(rating_diff) / 500.0, abs(power_diff) / 45.0), 1.0)
    draw_probability = max(0.16, min(0.31, 0.29 - 0.11 * mismatch))
    non_draw = 1.0 - draw_probability
    rating_targets = {
        "H": non_draw * rating_expected_home,
        "D": draw_probability,
        "A": non_draw * (1.0 - rating_expected_home),
    }
    blend_weight = min(max(0.08 + mismatch * 0.18, (abs(rating_diff) - 60.0) / 480.0), 0.70)
    return _normalize(
        {
            label: (1.0 - blend_weight) * probabilities[label] + blend_weight * rating_targets[label]
            for label in ("H", "D", "A")
        }
    )


def calibrate_probabilities_for_injury_context(probabilities: dict[str, float], features: dict[str, float]) -> dict[str, float]:
    home_penalty = float(features.get("home_injury_penalty") or 0.0)
    away_penalty = float(features.get("away_injury_penalty") or 0.0)
    injury_diff = away_penalty - home_penalty
    if abs(injury_diff) < 0.005:
        return probabilities

    shift = min(max(injury_diff * 0.35, -0.08), 0.08)
    adjusted = {
        "H": max(probabilities["H"] + shift, 0.02),
        "D": max(probabilities["D"] - abs(shift) * 0.20, 0.08),
        "A": max(probabilities["A"] - shift, 0.02),
    }
    return _normalize(adjusted)


def _payload_uses_injury_features(payload: dict[str, object]) -> bool:
    feature_columns = payload.get("feature_columns")
    if not isinstance(feature_columns, list):
        return False
    return any(isinstance(column, str) and "injury" in column for column in feature_columns)


def _probabilities_from_payload(features: dict[str, float], payload: dict[str, object]) -> dict[str, float]:
    feature_columns = payload.get("feature_columns")
    if not feature_columns:
        return fallback_probabilities(features)
    vector = np.asarray([[features.get(column, 0.0) for column in feature_columns]], dtype=float)

    if payload.get("model_family") == "two_stage":
        draw_model = payload["draw_model"]
        home_away_model = payload["home_away_model"]
        draw_probability = _binary_positive_probability(draw_model, vector, 1)
        home_given_non_draw = _binary_positive_probability(home_away_model, vector, "H")
        draw_calibrator = payload.get("draw_calibrator")
        home_calibrator = payload.get("home_calibrator")
        if draw_calibrator is not None:
            draw_probability = float(draw_calibrator.transform(np.asarray([draw_probability]))[0])
        if home_calibrator is not None:
            home_given_non_draw = float(home_calibrator.transform(np.asarray([home_given_non_draw]))[0])
        draw_probability = min(max(draw_probability, 0.0), 1.0)
        home_given_non_draw = min(max(home_given_non_draw, 0.0), 1.0)
        return _normalize(
            {
                "H": (1.0 - draw_probability) * home_given_non_draw,
                "D": draw_probability,
                "A": (1.0 - draw_probability) * (1.0 - home_given_non_draw),
            }
        )

    model = payload["model"]
    probabilities = model.predict_proba(vector)[0]
    proba_map = dict(zip(model.classes_, probabilities, strict=False))
    mapped = {
        "H": float(proba_map.get("H", 0.0)),
        "D": float(proba_map.get("D", 0.0)),
        "A": float(proba_map.get("A", 0.0)),
    }
    calibrator = payload.get("probability_calibrator")
    if calibrator is not None:
        labels = payload["labels"]
        ordered = np.asarray([mapped[label] for label in labels], dtype=float).reshape(1, -1)
        calibrated = calibrator.transform(ordered)[0]
        mapped = {label: float(probability) for label, probability in zip(labels, calibrated, strict=False)}
    return _normalize(mapped)


def predict_result_label(probabilities: dict[str, float], draw_decision_rule: dict[str, float] | None = None) -> str:
    if draw_decision_rule:
        draw_min_prob = float(draw_decision_rule.get("draw_min_prob", 1.0))
        difference_threshold = float(draw_decision_rule.get("home_away_prob_diff_threshold", 0.0))
        if abs(probabilities["H"] - probabilities["A"]) < difference_threshold and probabilities["D"] > draw_min_prob:
            return "D"
    return max(probabilities, key=probabilities.get)


def predict_probabilities(features: dict[str, float]) -> tuple[dict[str, float], bool]:
    payload = load_model()
    if not payload:
        probabilities = calibrate_probabilities_for_power_gap(fallback_probabilities(features), features)
        return calibrate_probabilities_for_injury_context(probabilities, features), False
    probabilities = calibrate_probabilities_for_power_gap(_probabilities_from_payload(features, payload), features)
    if not _payload_uses_injury_features(payload):
        probabilities = calibrate_probabilities_for_injury_context(probabilities, features)
    return probabilities, True


def predict_probabilities_with_result(features: dict[str, float]) -> tuple[dict[str, float], str, bool]:
    payload = load_model()
    if not payload:
        probabilities = calibrate_probabilities_for_power_gap(fallback_probabilities(features), features)
        probabilities = calibrate_probabilities_for_injury_context(probabilities, features)
        return probabilities, predict_result_label(probabilities), False
    probabilities = calibrate_probabilities_for_power_gap(_probabilities_from_payload(features, payload), features)
    if not _payload_uses_injury_features(payload):
        probabilities = calibrate_probabilities_for_injury_context(probabilities, features)
    rule = payload.get("draw_decision_rule")
    return probabilities, predict_result_label(probabilities, rule if isinstance(rule, dict) else None), True
