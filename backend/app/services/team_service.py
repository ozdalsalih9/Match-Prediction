"""Team query service."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.data.normalization import normalize_team_name
from app.models.match import Match
from app.models.team import Team


def search_teams(db: Session, query: str, limit: int = 10, league: str | None = None) -> list[Team]:
    normalized = normalize_team_name(query)
    if not normalized:
        return []
    query_stmt = select(Team).where(Team.normalized_name.contains(normalized))
    if league:
        home_ids = select(Match.home_team_id).where(Match.league == league)
        away_ids = select(Match.away_team_id).where(Match.league == league)
        query_stmt = query_stmt.where(Team.id.in_(home_ids.union(away_ids)))
    return list(db.scalars(query_stmt.order_by(Team.name.asc()).limit(limit)))


def get_team(db: Session, team_id: int) -> Team | None:
    return db.get(Team, team_id)
