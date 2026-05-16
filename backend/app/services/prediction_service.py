"""Prediction orchestration service."""

from __future__ import annotations

import json
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ml.features import build_matchup_features
from app.ml.poisson import predict_score_probabilities
from app.ml.predict import predict_probabilities_with_result
from app.models.model_run import ModelRun
from app.models.prediction import Prediction
from app.models.team import Team
from app.llm.fallback import template_explanation
from app.news.mock_provider import MockNewsProvider
from app.schemas.prediction import PredictionResponse, ScorePrediction
from app.services.explanation_service import explain_prediction

DISCLAIMER = "Bu sistem kesin sonuc vermez, sadece veri tabanli tahmindir."


def _build_prediction_response(
    home: Team,
    away: Team,
    probabilities: dict[str, float],
    predicted_result: str,
    model_available: bool,
    features: dict[str, float],
    score_result: object,
    explanation: str,
) -> PredictionResponse:
    scores = score_result.scores
    return PredictionResponse(
        home_team_id=home.id,
        away_team_id=away.id,
        home_win_probability=probabilities["H"],
        draw_probability=probabilities["D"],
        away_win_probability=probabilities["A"],
        predicted_result=predicted_result,
        home_clubelo_rating=features.get("home_clubelo_rating") or None,
        away_clubelo_rating=features.get("away_clubelo_rating") or None,
        clubelo_rating_diff=features.get("clubelo_rating_diff") or None,
        home_clubelo_power_score=features.get("home_clubelo_power_score") or None,
        away_clubelo_power_score=features.get("away_clubelo_power_score") or None,
        clubelo_power_diff=features.get("clubelo_power_diff") or None,
        expected_home_goals=score_result.expected_home_goals,
        expected_away_goals=score_result.expected_away_goals,
        home_injury_penalty=float(features.get("home_injury_penalty") or 0.0),
        away_injury_penalty=float(features.get("away_injury_penalty") or 0.0),
        injury_impact_diff=float(features.get("injury_impact_diff") or 0.0),
        home_missing_players_count=int(features.get("home_missing_players_count") or 0),
        away_missing_players_count=int(features.get("away_missing_players_count") or 0),
        score_model_available=score_result.score_model_available,
        score_method=score_result.score_method,
        top_scores=[
            ScorePrediction(home_goals=score.home_goals, away_goals=score.away_goals, probability=score.probability)
            for score in scores
        ],
        explanation=explanation,
        model_available=model_available,
        disclaimer=DISCLAIMER,
    )


def predict_match_summary(
    db: Session,
    home: Team,
    away: Team,
    match_date: date | None = None,
) -> PredictionResponse:
    features = build_matchup_features(db, home.id, away.id, match_date=match_date)
    return predict_match_summary_from_features(db, home, away, features, match_date=match_date)


def predict_match_summary_from_features(
    db: Session,
    home: Team,
    away: Team,
    features: dict[str, float],
    match_date: date | None = None,
) -> PredictionResponse:
    probabilities, predicted_result, model_available = predict_probabilities_with_result(features)
    score_result = predict_score_probabilities(
        db,
        home.id,
        away.id,
        outcome_probabilities=probabilities,
        features=features,
        reference_date=match_date,
    )
    explanation = template_explanation(home.name, away.name, probabilities, model_available)
    return _build_prediction_response(
        home,
        away,
        probabilities,
        predicted_result,
        model_available,
        features,
        score_result,
        explanation,
    )


async def predict_match(db: Session, home: Team, away: Team) -> PredictionResponse:
    features = build_matchup_features(db, home.id, away.id)
    probabilities, predicted_result, model_available = predict_probabilities_with_result(features)
    score_result = predict_score_probabilities(db, home.id, away.id, outcome_probabilities=probabilities, features=features)
    scores = score_result.scores
    news_provider = MockNewsProvider()
    news = news_provider.impacts_for_team(home.name) + news_provider.impacts_for_team(away.name)
    payload = {
        "home_team": home.name,
        "away_team": away.name,
        "probabilities": probabilities,
        "predicted_result": predicted_result,
        "features": features,
        "expected_home_goals": score_result.expected_home_goals,
        "expected_away_goals": score_result.expected_away_goals,
        "score_method": score_result.score_method,
        "top_scores": [score.__dict__ for score in scores],
        "news": [item.model_dump() for item in news],
        "disclaimer": DISCLAIMER,
    }
    explanation = await explain_prediction(home.name, away.name, probabilities, model_available, payload)
    latest_run = db.scalar(select(ModelRun).order_by(ModelRun.trained_at.desc(), ModelRun.id.desc()).limit(1))
    stored = Prediction(
        home_team_id=home.id,
        away_team_id=away.id,
        home_win_prob=probabilities["H"],
        draw_prob=probabilities["D"],
        away_win_prob=probabilities["A"],
        top_scores_json=json.dumps([score.__dict__ for score in scores]),
        explanation=explanation,
        model_run_id=latest_run.id if latest_run and model_available else None,
    )
    db.add(stored)
    db.commit()
    return _build_prediction_response(
        home,
        away,
        probabilities,
        predicted_result,
        model_available,
        features,
        score_result,
        explanation,
    )
