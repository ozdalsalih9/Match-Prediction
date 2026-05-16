"""Poisson-based score prediction utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.ml.model_store import load_score_model
from app.models.match import Match


@dataclass(frozen=True)
class ScoreProbability:
    home_goals: int
    away_goals: int
    probability: float


@dataclass(frozen=True)
class ScorePredictionResult:
    scores: list[ScoreProbability]
    expected_home_goals: float
    expected_away_goals: float
    score_model_available: bool
    score_method: str


def poisson_probability(lmbda: float, goals: int) -> float:
    lmbda = max(lmbda, 0.05)
    return (math.exp(-lmbda) * (lmbda**goals)) / math.factorial(goals)


def clamp_expected_goals(value: float) -> float:
    return max(min(float(value), 5.0), 0.05)


def recency_weight(match_date: date, reference_date: date, half_life_days: int = 365) -> float:
    age_days = max((reference_date - match_date).days, 0)
    return float(0.5 ** (age_days / max(half_life_days, 1)))


def weighted_average(values: list[tuple[float, float]], fallback: float) -> float:
    total_weight = sum(weight for _, weight in values)
    if total_weight <= 0:
        return fallback
    return float(sum(value * weight for value, weight in values) / total_weight)


def dixon_coles_tau(home_goals: int, away_goals: int, home_xg: float, away_xg: float, rho: float) -> float:
    if home_goals == 0 and away_goals == 0:
        return 1.0 - home_xg * away_xg * rho
    if home_goals == 0 and away_goals == 1:
        return 1.0 + home_xg * rho
    if home_goals == 1 and away_goals == 0:
        return 1.0 + away_xg * rho
    if home_goals == 1 and away_goals == 1:
        return 1.0 - rho
    return 1.0


def score_probability_matrix(
    home_expected_goals: float,
    away_expected_goals: float,
    max_goals: int = 8,
    rho: float | None = None,
) -> list[ScoreProbability]:
    home_xg = clamp_expected_goals(home_expected_goals)
    away_xg = clamp_expected_goals(away_expected_goals)
    scores: list[ScoreProbability] = []
    for home_goals in range(max_goals + 1):
        home_probability = poisson_probability(home_xg, home_goals)
        for away_goals in range(max_goals + 1):
            probability = home_probability * poisson_probability(away_xg, away_goals)
            if rho is not None:
                probability *= max(dixon_coles_tau(home_goals, away_goals, home_xg, away_xg, rho), 0.01)
            scores.append(ScoreProbability(home_goals, away_goals, probability))

    total = sum(score.probability for score in scores) or 1.0
    return [
        ScoreProbability(score.home_goals, score.away_goals, score.probability / total)
        for score in scores
    ]


def result_probabilities_from_expected_goals(
    home_expected_goals: float,
    away_expected_goals: float,
    max_goals: int = 8,
) -> tuple[float, float, float]:
    home_win = 0.0
    draw = 0.0
    away_win = 0.0
    for home_goals in range(max_goals + 1):
        home_probability = poisson_probability(home_expected_goals, home_goals)
        for away_goals in range(max_goals + 1):
            probability = home_probability * poisson_probability(away_expected_goals, away_goals)
            if home_goals > away_goals:
                home_win += probability
            elif home_goals == away_goals:
                draw += probability
            else:
                away_win += probability
    total = home_win + draw + away_win
    if total <= 0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    return home_win / total, draw / total, away_win / total


def score_outcome(score: ScoreProbability) -> str:
    if score.home_goals > score.away_goals:
        return "H"
    if score.away_goals > score.home_goals:
        return "A"
    return "D"


def blended_outcome_targets(
    poisson_outcome_totals: dict[str, float],
    outcome_probabilities: dict[str, float],
    blend_weight: float = 0.35,
) -> dict[str, float]:
    raw_total = sum(max(value, 0.0) for value in poisson_outcome_totals.values()) or 1.0
    model_total = sum(max(float(outcome_probabilities.get(label, 0.0)), 0.0) for label in ("H", "D", "A")) or 1.0
    weight = max(0.0, min(blend_weight, 1.0))
    targets = {
        label: (1.0 - weight) * (max(poisson_outcome_totals.get(label, 0.0), 0.0) / raw_total)
        + weight * (max(float(outcome_probabilities.get(label, 0.0)), 0.0) / model_total)
        for label in ("H", "D", "A")
    }
    total = sum(targets.values()) or 1.0
    return {label: value / total for label, value in targets.items()}


def expected_goals(
    db: Session,
    home_team_id: int,
    away_team_id: int,
    reference_date: date | None = None,
    half_life_days: int = 365,
) -> tuple[float, float]:
    return time_weighted_expected_goals(
        db,
        home_team_id,
        away_team_id,
        reference_date=reference_date,
        half_life_days=half_life_days,
    )


def time_weighted_expected_goals(
    db: Session,
    home_team_id: int,
    away_team_id: int,
    reference_date: date | None = None,
    half_life_days: int = 365,
) -> tuple[float, float]:
    if db is None:
        return 1.25, 1.05

    target_date = reference_date or date.today()
    matches = list(
        db.scalars(
            select(Match).where(
                Match.date < target_date,
                or_(
                    Match.home_team_id.in_([home_team_id, away_team_id]),
                    Match.away_team_id.in_([home_team_id, away_team_id]),
                )
            )
        )
    )
    if not matches:
        return 1.25, 1.05

    weighted_home_goals = [(float(match.home_goals), recency_weight(match.date, target_date, half_life_days)) for match in matches]
    weighted_away_goals = [(float(match.away_goals), recency_weight(match.date, target_date, half_life_days)) for match in matches]
    league_home_avg = weighted_average(weighted_home_goals, 1.35)
    league_away_avg = weighted_average(weighted_away_goals, 1.10)

    home_home_for = [
        (float(match.home_goals), recency_weight(match.date, target_date, half_life_days))
        for match in matches
        if match.home_team_id == home_team_id
    ]
    home_home_against = [
        (float(match.away_goals), recency_weight(match.date, target_date, half_life_days))
        for match in matches
        if match.home_team_id == home_team_id
    ]
    away_away_for = [
        (float(match.away_goals), recency_weight(match.date, target_date, half_life_days))
        for match in matches
        if match.away_team_id == away_team_id
    ]
    away_away_against = [
        (float(match.home_goals), recency_weight(match.date, target_date, half_life_days))
        for match in matches
        if match.away_team_id == away_team_id
    ]

    home_all_for = [
        (
            float(match.home_goals if match.home_team_id == home_team_id else match.away_goals),
            recency_weight(match.date, target_date, half_life_days) * 0.72,
        )
        for match in matches
        if match.home_team_id == home_team_id or match.away_team_id == home_team_id
    ]
    home_all_against = [
        (
            float(match.away_goals if match.home_team_id == home_team_id else match.home_goals),
            recency_weight(match.date, target_date, half_life_days) * 0.72,
        )
        for match in matches
        if match.home_team_id == home_team_id or match.away_team_id == home_team_id
    ]
    away_all_for = [
        (
            float(match.home_goals if match.home_team_id == away_team_id else match.away_goals),
            recency_weight(match.date, target_date, half_life_days) * 0.72,
        )
        for match in matches
        if match.home_team_id == away_team_id or match.away_team_id == away_team_id
    ]
    away_all_against = [
        (
            float(match.away_goals if match.home_team_id == away_team_id else match.home_goals),
            recency_weight(match.date, target_date, half_life_days) * 0.72,
        )
        for match in matches
        if match.home_team_id == away_team_id or match.away_team_id == away_team_id
    ]

    home_attack = weighted_average(home_home_for + home_all_for, league_home_avg)
    home_defense_allowed = weighted_average(home_home_against + home_all_against, league_away_avg)
    away_attack = weighted_average(away_away_for + away_all_for, league_away_avg)
    away_defense_allowed = weighted_average(away_away_against + away_all_against, league_home_avg)

    home_attack_strength = home_attack / max(league_home_avg, 0.05)
    away_defense_weakness = away_defense_allowed / max(league_home_avg, 0.05)
    away_attack_strength = away_attack / max(league_away_avg, 0.05)
    home_defense_weakness = home_defense_allowed / max(league_away_avg, 0.05)

    home_xg = league_home_avg * (0.60 * home_attack_strength + 0.40 * away_defense_weakness)
    away_xg = league_away_avg * (0.60 * away_attack_strength + 0.40 * home_defense_weakness)
    return clamp_expected_goals(home_xg), clamp_expected_goals(away_xg)


def estimate_dixon_coles_rho(
    db: Session,
    home_team_id: int,
    away_team_id: int,
    reference_date: date | None = None,
    half_life_days: int = 365,
) -> float:
    if db is None:
        return -0.04

    target_date = reference_date or date.today()
    matches = list(
        db.scalars(
            select(Match)
            .where(
                Match.date < target_date,
                or_(
                    Match.home_team_id.in_([home_team_id, away_team_id]),
                    Match.away_team_id.in_([home_team_id, away_team_id]),
                ),
            )
            .order_by(Match.date.desc())
            .limit(160)
        )
    )
    if len(matches) < 12:
        return -0.04

    weighted_low_draw = 0.0
    weighted_adjacent = 0.0
    weighted_total = 0.0
    for match in matches:
        weight = recency_weight(match.date, target_date, half_life_days)
        weighted_total += weight
        weighted_low_draw += weight * float((match.home_goals, match.away_goals) in {(0, 0), (1, 1)})
        weighted_adjacent += weight * float((match.home_goals, match.away_goals) in {(1, 0), (0, 1)})

    if weighted_total <= 0:
        return -0.04

    low_draw_rate = weighted_low_draw / weighted_total
    adjacent_rate = weighted_adjacent / weighted_total
    rho = 0.36 * (adjacent_rate - low_draw_rate) - 0.035
    return max(min(float(rho), 0.08), -0.14)


def adjust_expected_goals_for_power_gap(
    home_xg: float,
    away_xg: float,
    features: dict[str, float] | None,
) -> tuple[float, float]:
    if not features:
        return home_xg, away_xg

    rating_diff = float(features.get("clubelo_rating_diff") or 0.0)
    if rating_diff == 0.0:
        rating_diff = float(features.get("elo_diff") or 0.0)
    power_diff = float(features.get("clubelo_power_diff") or 0.0)

    rating_signal = max(min(rating_diff / 400.0, 1.5), -1.5)
    power_signal = max(min(power_diff / 100.0, 1.0), -1.0)
    signal = 0.75 * rating_signal + 0.25 * power_signal

    # Shift expected goal difference while preserving a plausible total-goals range.
    shift = max(min(signal * 0.65, 0.95), -0.95)
    total = max(min(home_xg + away_xg + abs(signal) * 0.25, 4.2), 1.6)
    adjusted_home = max(min((total / 2.0) + shift, 3.8), 0.2)
    adjusted_away = max(min((total / 2.0) - shift, 3.8), 0.2)
    return adjusted_home, adjusted_away


def calibrate_expected_goals_for_power_gap(
    home_xg: float,
    away_xg: float,
    features: dict[str, float] | None,
) -> tuple[float, float, bool]:
    """Correct score-model xG when a strong external rating gap is present."""
    if not features:
        return home_xg, away_xg, False

    rating_diff = float(features.get("clubelo_rating_diff") or 0.0)
    power_diff = float(features.get("clubelo_power_diff") or 0.0)
    if abs(rating_diff) < 180.0 and abs(power_diff) < 14.0:
        return home_xg, away_xg, False

    rating_signal = max(min(rating_diff / 400.0, 1.5), -1.5)
    power_signal = max(min(power_diff / 35.0, 1.2), -1.2)
    signal = (0.8 * rating_signal) + (0.2 * power_signal)
    target_goal_diff = max(min(signal * 1.25, 1.75), -1.75)

    current_total = home_xg + away_xg
    mismatch_discount = min(abs(signal) * 0.28, 0.45)
    target_total = max(min(current_total - mismatch_discount, 3.35), 2.15)
    if abs(target_goal_diff) > target_total - 0.45:
        target_goal_diff = math.copysign(target_total - 0.45, target_goal_diff)

    target_home = (target_total + target_goal_diff) / 2.0
    target_away = (target_total - target_goal_diff) / 2.0

    strength = max(min((abs(rating_diff) - 160.0) / 260.0, 0.75), 0.25)
    calibrated_home = (1.0 - strength) * home_xg + strength * target_home
    calibrated_away = (1.0 - strength) * away_xg + strength * target_away
    return clamp_expected_goals(calibrated_home), clamp_expected_goals(calibrated_away), True


def top_score_predictions(
    db: Session,
    home_team_id: int,
    away_team_id: int,
    outcome_probabilities: dict[str, float] | None = None,
    features: dict[str, float] | None = None,
    max_goals: int = 8,
    limit: int = 5,
) -> list[ScoreProbability]:
    return predict_score_probabilities(
        db,
        home_team_id,
        away_team_id,
        outcome_probabilities=outcome_probabilities,
        features=features,
        max_goals=max_goals,
        limit=limit,
    ).scores


def _expected_goals_from_score_model(features: dict[str, float]) -> tuple[float, float, float, str] | None:
    payload = load_score_model()
    if not payload:
        return None
    feature_columns = payload.get("feature_columns")
    home_model = payload.get("home_goal_model")
    away_model = payload.get("away_goal_model")
    if not feature_columns or home_model is None or away_model is None:
        return None
    vector = np.asarray([[float(features.get(column, 0.0)) for column in feature_columns]], dtype=float)
    home_xg = clamp_expected_goals(float(home_model.predict(vector)[0]))
    away_xg = clamp_expected_goals(float(away_model.predict(vector)[0]))
    rho = float(payload.get("rho", -0.08))
    method = str(payload.get("score_method", payload.get("model_name", "score_regression_poisson_dc")))
    return home_xg, away_xg, rho, method


def predict_score_probabilities(
    db: Session,
    home_team_id: int,
    away_team_id: int,
    outcome_probabilities: dict[str, float] | None = None,
    features: dict[str, float] | None = None,
    reference_date: date | None = None,
    max_goals: int = 8,
    limit: int = 5,
) -> ScorePredictionResult:
    target_date = reference_date or date.today()
    model_prediction = _expected_goals_from_score_model(features or {}) if features else None
    if model_prediction is not None:
        home_xg, away_xg, rho, method = model_prediction
        if db is not None:
            weighted_home_xg, weighted_away_xg = time_weighted_expected_goals(
                db,
                home_team_id,
                away_team_id,
                reference_date=target_date,
            )
            home_xg = clamp_expected_goals((0.68 * home_xg) + (0.32 * weighted_home_xg))
            away_xg = clamp_expected_goals((0.68 * away_xg) + (0.32 * weighted_away_xg))
            rho = 0.55 * rho + 0.45 * estimate_dixon_coles_rho(
                db,
                home_team_id,
                away_team_id,
                reference_date=target_date,
            )
            method = f"{method}_time_blended"
        home_xg, away_xg, calibrated = calibrate_expected_goals_for_power_gap(home_xg, away_xg, features)
        if calibrated:
            method = f"{method}_power_calibrated"
        score_model_available = True
    else:
        home_xg, away_xg = time_weighted_expected_goals(
            db,
            home_team_id,
            away_team_id,
            reference_date=target_date,
        )
        home_xg, away_xg = adjust_expected_goals_for_power_gap(home_xg, away_xg, features)
        rho = estimate_dixon_coles_rho(
            db,
            home_team_id,
            away_team_id,
            reference_date=target_date,
        )
        method = "fallback_time_weighted_poisson_dixon_coles"
        score_model_available = False

    raw_scores = score_probability_matrix(home_xg, away_xg, max_goals=max_goals, rho=rho)
    outcome_totals = {"H": 0.0, "D": 0.0, "A": 0.0}
    for score in raw_scores:
        outcome_totals[score_outcome(score)] += score.probability

    outcome_targets = (
        blended_outcome_targets(outcome_totals, outcome_probabilities, blend_weight=0.25)
        if outcome_probabilities
        else None
    )
    scores: list[ScoreProbability] = []
    for score in raw_scores:
        probability = score.probability
        if outcome_targets:
            outcome = score_outcome(score)
            base = outcome_totals[outcome] or 1.0
            probability *= outcome_targets[outcome] / base
        scores.append(ScoreProbability(score.home_goals, score.away_goals, probability))

    total = sum(score.probability for score in scores) or 1.0
    normalized = [
        ScoreProbability(score.home_goals, score.away_goals, score.probability / total)
        for score in scores
    ]
    top_scores = select_display_scores(normalized, outcome_targets or outcome_totals, limit=limit)
    return ScorePredictionResult(
        scores=top_scores,
        expected_home_goals=home_xg,
        expected_away_goals=away_xg,
        score_model_available=score_model_available,
        score_method=method,
    )


def select_display_scores(
    scores: list[ScoreProbability],
    outcome_targets: dict[str, float],
    limit: int = 5,
) -> list[ScoreProbability]:
    """Choose scorelines that are probabilistic but coherent with the main outcome."""
    ordered = sorted(scores, key=lambda item: item.probability, reverse=True)
    selected: list[ScoreProbability] = []
    selected_keys: set[tuple[int, int]] = set()

    def add(score: ScoreProbability) -> None:
        key = (score.home_goals, score.away_goals)
        if key not in selected_keys and len(selected) < limit:
            selected.append(score)
            selected_keys.add(key)

    best_by_outcome: dict[str, ScoreProbability] = {}
    for score in ordered:
        best_by_outcome.setdefault(score_outcome(score), score)

    dominant_outcome = max(("H", "D", "A"), key=lambda label: outcome_targets.get(label, 0.0))
    dominant_probability = float(outcome_targets.get(dominant_outcome, 0.0))
    runner_up_probability = max(
        float(outcome_targets.get(label, 0.0)) for label in ("H", "D", "A") if label != dominant_outcome
    )
    is_clear_favorite = dominant_outcome != "D" and dominant_probability >= 0.56 and (
        dominant_probability - runner_up_probability
    ) >= 0.22

    if is_clear_favorite:
        for score in ordered:
            if score_outcome(score) == dominant_outcome:
                add(score)
            if len(selected) >= min(limit, 4):
                break
    elif dominant_outcome != "D" and dominant_probability >= 0.36:
        candidate = best_by_outcome.get(dominant_outcome)
        if candidate:
            add(candidate)
        elif ordered:
            add(ordered[0])
    elif ordered:
        add(ordered[0])

    for outcome in sorted(("H", "D", "A"), key=lambda label: outcome_targets.get(label, 0.0), reverse=True):
        target = float(outcome_targets.get(outcome, 0.0))
        candidate = best_by_outcome.get(outcome)
        if is_clear_favorite and outcome != dominant_outcome and target < 0.24:
            continue
        if candidate and target >= 0.14 and candidate.probability >= 0.01:
            add(candidate)

    outcome_counts = {"H": 0, "D": 0, "A": 0}
    for score in selected:
        outcome_counts[score_outcome(score)] += 1
    for score in ordered:
        outcome = score_outcome(score)
        if is_clear_favorite and outcome != dominant_outcome and float(outcome_targets.get(outcome, 0.0)) < 0.24:
            continue
        if not is_clear_favorite and outcome_counts[outcome] >= 3 and len(selected) < limit:
            alternatives = [
                item
                for item in ordered
                if (item.home_goals, item.away_goals) not in selected_keys
                and outcome_counts[score_outcome(item)] < 3
                and item.probability >= score.probability * 0.55
            ]
            if alternatives:
                score = alternatives[0]
                outcome = score_outcome(score)
        before = len(selected)
        add(score)
        if len(selected) > before:
            outcome_counts[outcome] += 1
        if len(selected) >= limit:
            break

    if not selected:
        return []
    return [selected[0], *sorted(selected[1:], key=lambda item: item.probability, reverse=True)]


def legacy_top_score_predictions(
    db: Session,
    home_team_id: int,
    away_team_id: int,
    outcome_probabilities: dict[str, float] | None = None,
    features: dict[str, float] | None = None,
    max_goals: int = 8,
    limit: int = 5,
) -> list[ScoreProbability]:
    home_xg, away_xg = expected_goals(db, home_team_id, away_team_id)
    home_xg, away_xg = adjust_expected_goals_for_power_gap(home_xg, away_xg, features)
    raw_scores: list[ScoreProbability] = []
    outcome_totals = {"H": 0.0, "D": 0.0, "A": 0.0}
    for home_goals in range(max_goals + 1):
        for away_goals in range(max_goals + 1):
            probability = poisson_probability(home_xg, home_goals) * poisson_probability(away_xg, away_goals)
            outcome = "H" if home_goals > away_goals else "A" if away_goals > home_goals else "D"
            outcome_totals[outcome] += probability
            raw_scores.append(ScoreProbability(home_goals, away_goals, probability))

    outcome_targets = (
        blended_outcome_targets(outcome_totals, outcome_probabilities)
        if outcome_probabilities
        else None
    )
    raw_total = sum(outcome_totals.values()) or 1.0
    scores: list[ScoreProbability] = []
    for score in raw_scores:
        outcome = score_outcome(score)
        probability = score.probability
        if outcome_targets:
            target = outcome_targets[outcome]
            base = (outcome_totals[outcome] / raw_total) or 1.0
            probability *= target / base
        scores.append(ScoreProbability(score.home_goals, score.away_goals, probability))

    total = sum(score.probability for score in scores) or 1.0
    scores = [
        ScoreProbability(score.home_goals, score.away_goals, score.probability / total)
        for score in scores
    ]
    return sorted(scores, key=lambda item: item.probability, reverse=True)[:limit]
