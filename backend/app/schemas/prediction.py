"""Prediction request and response schemas."""

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    home_team_id: int = Field(gt=0)
    away_team_id: int = Field(gt=0)


class ScorePrediction(BaseModel):
    home_goals: int
    away_goals: int
    probability: float


class PredictionResponse(BaseModel):
    home_team_id: int
    away_team_id: int
    home_win_probability: float
    draw_probability: float
    away_win_probability: float
    predicted_result: str
    home_clubelo_rating: float | None = None
    away_clubelo_rating: float | None = None
    clubelo_rating_diff: float | None = None
    home_clubelo_power_score: float | None = None
    away_clubelo_power_score: float | None = None
    clubelo_power_diff: float | None = None
    expected_home_goals: float | None = None
    expected_away_goals: float | None = None
    home_injury_penalty: float = 0.0
    away_injury_penalty: float = 0.0
    injury_impact_diff: float = 0.0
    home_missing_players_count: int = 0
    away_missing_players_count: int = 0
    score_model_available: bool = False
    score_method: str | None = None
    top_scores: list[ScorePrediction]
    explanation: str
    model_available: bool
    disclaimer: str
