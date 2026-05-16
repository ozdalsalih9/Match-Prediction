"""Match endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.errors import not_found
from app.schemas.match import MatchRead
from app.services.match_service import recent_matches
from app.services.team_service import get_team

router = APIRouter(prefix="/matches", tags=["matches"])


@router.get("/recent/{team_id}", response_model=list[MatchRead])
def recent(team_id: int, db: Session = Depends(get_db)) -> list[MatchRead]:
    if not get_team(db, team_id):
        raise not_found("Team not found")
    matches = recent_matches(db, team_id)
    return [
        MatchRead(
            id=match.id,
            league=match.league,
            season=match.season,
            date=match.date,
            home_team_id=match.home_team_id,
            away_team_id=match.away_team_id,
            home_team=match.home_team.name,
            away_team=match.away_team.name,
            home_goals=match.home_goals,
            away_goals=match.away_goals,
            result=match.result,
        )
        for match in matches
    ]

