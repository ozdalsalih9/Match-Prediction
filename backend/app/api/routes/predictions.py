"""Prediction endpoint."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.errors import not_found
from app.schemas.prediction import PredictionRequest, PredictionResponse
from app.services.prediction_service import predict_match
from app.services.team_service import get_team

router = APIRouter(tags=["predictions"])


@router.post("/predict", response_model=PredictionResponse)
async def predict(payload: PredictionRequest, db: Session = Depends(get_db)) -> PredictionResponse:
    if payload.home_team_id == payload.away_team_id:
        raise not_found("Home and away teams must be different")
    home = get_team(db, payload.home_team_id)
    away = get_team(db, payload.away_team_id)
    if not home or not away:
        raise not_found("Home or away team not found")
    return await predict_match(db, home, away)

