"""Match query service."""

from __future__ import annotations

from app.ml.features import recent_team_matches
from app.models.match import Match
from sqlalchemy.orm import Session


def recent_matches(db: Session, team_id: int, limit: int = 5) -> list[Match]:
    return recent_team_matches(db, team_id, limit)

