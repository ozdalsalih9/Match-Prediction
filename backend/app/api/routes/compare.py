"""Team comparison endpoint."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.errors import not_found
from app.schemas.compare import CompareResponse
from app.services.comparison_service import compare_teams
from app.services.team_service import get_team

router = APIRouter(tags=["compare"])


@router.get("/compare", response_model=CompareResponse)
def compare(home: int, away: int, db: Session = Depends(get_db)) -> CompareResponse:
    home_team = get_team(db, home)
    away_team = get_team(db, away)
    if not home_team or not away_team:
        raise not_found("Home or away team not found")
    return compare_teams(db, home_team, away_team)

