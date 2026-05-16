"""Upcoming fixture integration for external football data providers."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.data.normalization import canonical_team_name, normalize_team_name
from app.models.team import Team
from app.schemas.fixture import ExternalFixture, FixtureListResponse, FixtureTeamRef


def _team_lookup(db: Session) -> dict[str, Team]:
    teams = list(db.scalars(select(Team)))
    lookup: dict[str, Team] = {}
    for team in teams:
        lookup[normalize_team_name(team.name)] = team
        lookup[normalize_team_name(canonical_team_name(team.name))] = team
    return lookup


def _match_local_team(source_name: str, lookup: dict[str, Team]) -> FixtureTeamRef:
    candidates = [
        source_name,
        canonical_team_name(source_name),
        source_name.replace("A.Ş.", "").replace("AS", "").strip(),
    ]
    for candidate in candidates:
        team = lookup.get(normalize_team_name(candidate))
        if team:
            return FixtureTeamRef(source_name=source_name, local_team_id=team.id, local_team_name=team.name)
    return FixtureTeamRef(source_name=source_name)


def _football_data_team_ref(raw_team: dict[str, Any], lookup: dict[str, Team]) -> FixtureTeamRef:
    team_ref = _match_local_team(str(raw_team.get("name", "")), lookup)
    crest = raw_team.get("crest")
    if isinstance(crest, str) and crest:
        team_ref.crest_url = crest
    return team_ref


def _actual_result(home_score: int | None, away_score: int | None) -> str | None:
    if home_score is None or away_score is None:
        return None
    if home_score > away_score:
        return "H"
    if away_score > home_score:
        return "A"
    return "D"


def _full_time_score(item: dict[str, Any]) -> tuple[int | None, int | None]:
    full_time = item.get("score", {}).get("fullTime", {})
    home_score = full_time.get("home")
    away_score = full_time.get("away")
    return (
        int(home_score) if isinstance(home_score, int) else None,
        int(away_score) if isinstance(away_score, int) else None,
    )


def _parse_football_data_match(item: dict[str, Any], lookup: dict[str, Team]) -> ExternalFixture:
    home = _football_data_team_ref(item.get("homeTeam", {}), lookup)
    away = _football_data_team_ref(item.get("awayTeam", {}), lookup)
    competition = str(item.get("competition", {}).get("name", "Unknown"))
    utc_date = datetime.fromisoformat(str(item["utcDate"]).replace("Z", "+00:00"))
    home_score, away_score = _full_time_score(item)
    return ExternalFixture(
        source_id=int(item["id"]),
        utc_date=utc_date,
        competition=competition,
        status=str(item.get("status", "SCHEDULED")),
        home=home,
        away=away,
        can_predict=home.local_team_id is not None and away.local_team_id is not None,
        home_score=home_score,
        away_score=away_score,
        actual_result=_actual_result(home_score, away_score),
    )


async def upcoming_fixtures(
    db: Session,
    date_from: date | None = None,
    days: int = 7,
    competitions: str | None = None,
    statuses: tuple[str, ...] = ("SCHEDULED",),
) -> FixtureListResponse:
    token = settings.football_data_api_token.strip()
    if not token:
        return FixtureListResponse(
            provider="football-data.org",
            token_configured=False,
            message="Güncel maçları çekmek için FOOTBALL_DATA_API_TOKEN tanımlanmalı.",
            fixtures=[],
        )

    start = date_from or date.today()
    end = start + timedelta(days=max(min(days, 14), 1) - 1)
    lookup = _team_lookup(db)
    raw_matches_by_id: dict[int, dict[str, Any]] = {}
    async with httpx.AsyncClient(timeout=12.0) as client:
        for status in statuses:
            params = {
                "dateFrom": start.isoformat(),
                "dateTo": end.isoformat(),
                "status": status,
            }
            if competitions:
                params["competitions"] = competitions
            response = await client.get(
                f"{settings.football_data_api_base_url.rstrip('/')}/matches",
                params=params,
                headers={"X-Auth-Token": token},
            )
            response.raise_for_status()
            for item in response.json().get("matches", []):
                if isinstance(item.get("id"), int):
                    raw_matches_by_id[int(item["id"])] = item

    fixtures = [_parse_football_data_match(item, lookup) for item in raw_matches_by_id.values()]
    fixtures.sort(key=lambda item: item.utc_date)
    return FixtureListResponse(
        provider="football-data.org",
        token_configured=True,
        message=None,
        fixtures=fixtures,
    )
