"""External fixture API schemas."""

from datetime import datetime

from pydantic import BaseModel

from app.schemas.prediction import PredictionResponse


class FixtureTeamRef(BaseModel):
    source_name: str
    crest_url: str | None = None
    local_team_id: int | None = None
    local_team_name: str | None = None


class ExternalFixture(BaseModel):
    source_id: int
    utc_date: datetime
    competition: str
    status: str
    home: FixtureTeamRef
    away: FixtureTeamRef
    can_predict: bool
    home_score: int | None = None
    away_score: int | None = None
    actual_result: str | None = None


class FixtureListResponse(BaseModel):
    provider: str
    token_configured: bool
    message: str | None = None
    fixtures: list[ExternalFixture]


class FixturePredictionItem(BaseModel):
    fixture: ExternalFixture
    prediction: PredictionResponse | None = None
    actual_result: str | None = None
    prediction_correct: bool | None = None


class FixturePredictionListResponse(BaseModel):
    provider: str
    token_configured: bool
    message: str | None = None
    predictions: list[FixturePredictionItem]
    skipped_fixtures: int = 0
