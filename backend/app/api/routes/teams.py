"""Team endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.errors import not_found
from app.schemas.team import TeamRead, TeamSearchResult
from app.services.team_service import get_team, search_teams

router = APIRouter(prefix="/teams", tags=["teams"])


@router.get("/search", response_model=list[TeamSearchResult])
def search(q: str, league: str | None = None, db: Session = Depends(get_db)) -> list[TeamSearchResult]:
    return [TeamSearchResult(id=team.id, name=team.name) for team in search_teams(db, q, league=league)]


@router.get("/{team_id}", response_model=TeamRead)
def read_team(team_id: int, db: Session = Depends(get_db)) -> TeamRead:
    team = get_team(db, team_id)
    if not team:
        raise not_found("Team not found")
    return TeamRead.model_validate(team)
