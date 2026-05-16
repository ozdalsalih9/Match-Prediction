"""API-Football injury integration with a local date-based cache."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.data.normalization import canonical_team_name, normalize_team_name
from app.models.advanced_metrics import InjuryFetchLog, TeamInjurySnapshot
from app.models.team import Team

SOURCE = "api-football"


@dataclass(frozen=True)
class InjuryRefreshResult:
    requested_dates: int
    fetched_dates: int
    skipped_dates: int
    mapped_snapshots: int


def _team_lookup(db: Session) -> dict[str, Team]:
    lookup: dict[str, Team] = {}
    for team in db.scalars(select(Team)):
        lookup[normalize_team_name(team.name)] = team
        lookup[normalize_team_name(canonical_team_name(team.name))] = team
    return lookup


def _match_local_team(source_name: str, lookup: dict[str, Team]) -> Team | None:
    candidates = [
        source_name,
        canonical_team_name(source_name),
        source_name.replace("A.Ş.", "").replace("A.S.", "").replace("AS", "").strip(),
        source_name.replace("FC", "").replace("FK", "").replace("SK", "").strip(),
    ]
    for candidate in candidates:
        team = lookup.get(normalize_team_name(candidate))
        if team:
            return team
    return None


def _absence_weight(player: dict[str, Any]) -> tuple[float, str]:
    absence_type = str(player.get("type") or "").lower()
    reason = str(player.get("reason") or "").lower()
    text = f"{absence_type} {reason}"
    if any(token in text for token in ("doubt", "questionable", "late fitness")):
        return 0.015, "doubtful"
    if any(token in text for token in ("suspend", "red card", "yellow cards")):
        return 0.03, "missing"
    if any(token in text for token in ("missing", "injury", "rupture", "fracture", "strain", "tear", "surgery")):
        return 0.035, "missing"
    return 0.02, "missing"


def _team_payload(records: list[dict[str, Any]]) -> dict[str, Any]:
    total_penalty = 0.0
    missing = 0
    doubtful = 0
    details: list[dict[str, Any]] = []
    league = records[0].get("league", {}) if records else {}
    source_team = records[0].get("team", {}) if records else {}
    for record in records:
        player = record.get("player", {}) or {}
        weight, status = _absence_weight(player)
        total_penalty += weight
        missing += int(status == "missing")
        doubtful += int(status == "doubtful")
        details.append(
            {
                "player_id": player.get("id"),
                "player_name": player.get("name"),
                "type": player.get("type"),
                "reason": player.get("reason"),
                "status": status,
                "penalty": weight,
            }
        )

    capped_penalty = min(total_penalty, 0.22)
    return {
        "source_team_id": source_team.get("id"),
        "source_team_name": str(source_team.get("name") or ""),
        "league_id": league.get("id"),
        "league_name": league.get("name"),
        "season": league.get("season"),
        "missing_players_count": missing,
        "doubtful_players_count": doubtful,
        "injury_penalty": capped_penalty,
        "confidence": min(0.95, 0.45 + len(records) * 0.08),
        "details_json": json.dumps(details, ensure_ascii=False),
    }


def _fetch_injuries_for_date(target_date: date) -> dict[str, Any]:
    token = settings.api_football_api_key.strip()
    if not token:
        raise ValueError("API_FOOTBALL_API_KEY is not configured.")
    with httpx.Client(timeout=20.0) as client:
        response = client.get(
            f"{settings.api_football_base_url.rstrip('/')}/injuries",
            params={"date": target_date.isoformat()},
            headers={"x-apisports-key": token},
        )
    response.raise_for_status()
    return response.json()


def _fetch_log_exists(db: Session, target_date: date) -> bool:
    return (
        db.scalar(
            select(InjuryFetchLog.id).where(
                InjuryFetchLog.source == SOURCE,
                InjuryFetchLog.snapshot_date == target_date,
            )
        )
        is not None
    )


def _upsert_snapshot(db: Session, team: Team, target_date: date, payload: dict[str, Any]) -> None:
    snapshot = db.scalar(
        select(TeamInjurySnapshot).where(
            TeamInjurySnapshot.source == SOURCE,
            TeamInjurySnapshot.team_id == team.id,
            TeamInjurySnapshot.snapshot_date == target_date,
        )
    )
    if snapshot is None:
        snapshot = TeamInjurySnapshot(
            source=SOURCE,
            team_id=team.id,
            snapshot_date=target_date,
            source_team_name=payload["source_team_name"] or team.name,
        )
        db.add(snapshot)
    snapshot.source_team_id = payload["source_team_id"]
    snapshot.source_team_name = payload["source_team_name"] or team.name
    snapshot.league_id = payload["league_id"]
    snapshot.league_name = payload["league_name"]
    snapshot.season = payload["season"]
    snapshot.missing_players_count = payload["missing_players_count"]
    snapshot.doubtful_players_count = payload["doubtful_players_count"]
    snapshot.injury_penalty = payload["injury_penalty"]
    snapshot.confidence = payload["confidence"]
    snapshot.details_json = payload["details_json"]
    snapshot.fetched_at = datetime.utcnow()


def refresh_api_football_injuries(
    db: Session,
    dates: list[date],
    max_requests: int | None = None,
    force: bool = False,
) -> InjuryRefreshResult:
    unique_dates = sorted(set(dates), reverse=True)
    request_limit = max_requests if max_requests is not None else settings.api_football_max_training_injury_requests
    request_limit = max(request_limit, 0)
    lookup = _team_lookup(db)
    fetched = 0
    skipped = 0
    mapped_total = 0

    for target_date in unique_dates:
        if fetched >= request_limit:
            skipped += 1
            continue
        if not force and _fetch_log_exists(db, target_date):
            skipped += 1
            continue

        status = "ok"
        message = None
        results_count = 0
        mapped_count = 0
        try:
            payload = _fetch_injuries_for_date(target_date)
            response_items = payload.get("response", [])
            results_count = int(payload.get("results") or len(response_items))
            grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
            teams_by_id: dict[int, Team] = {}
            for item in response_items:
                source_team_name = str((item.get("team") or {}).get("name") or "")
                team = _match_local_team(source_team_name, lookup)
                if team is None:
                    continue
                grouped[team.id].append(item)
                teams_by_id[team.id] = team
            for team_id, records in grouped.items():
                _upsert_snapshot(db, teams_by_id[team_id], target_date, _team_payload(records))
                mapped_count += 1
            mapped_total += mapped_count
        except Exception as exc:  # keep the training path resilient when the external API is unavailable
            status = "error"
            message = str(exc)

        db.add(
            InjuryFetchLog(
                source=SOURCE,
                snapshot_date=target_date,
                status=status,
                results_count=results_count,
                mapped_team_count=mapped_count,
                message=message,
            )
        )
        db.commit()
        fetched += 1

    return InjuryRefreshResult(
        requested_dates=len(unique_dates),
        fetched_dates=fetched,
        skipped_dates=skipped,
        mapped_snapshots=mapped_total,
    )

