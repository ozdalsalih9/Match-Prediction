"""External rating persistence and lookup helpers."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from app.data.normalization import normalize_team_name
from app.models.external_rating import ExternalTeamRating
from app.ratings.clubelo import fetch_clubelo_by_date, normalize_clubelo_to_power_score

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TEAM_MAPPING_PATH = PROJECT_ROOT / "config" / "team_name_mapping.json"


def load_team_name_mapping() -> dict[str, str]:
    if not TEAM_MAPPING_PATH.exists():
        return {}
    return json.loads(TEAM_MAPPING_PATH.read_text(encoding="utf-8"))


def clubelo_name_for_team(team_name: str) -> str:
    mapping = load_team_name_mapping()
    return mapping.get(team_name, team_name)


def _clubelo_columns(df: pd.DataFrame) -> tuple[str, str, str | None, str | None]:
    team_column = "Club" if "Club" in df.columns else "Team"
    elo_column = "Elo" if "Elo" in df.columns else "From"
    rank_column = "Rank" if "Rank" in df.columns else None
    country_column = "Country" if "Country" in df.columns else None
    return team_column, elo_column, rank_column, country_column


def import_clubelo_by_date(db: Session, rating_date: date) -> list[ExternalTeamRating]:
    df = normalize_clubelo_to_power_score(fetch_clubelo_by_date(rating_date.isoformat()))
    team_column, elo_column, rank_column, country_column = _clubelo_columns(df)
    rows: list[ExternalTeamRating] = []
    for index, item in df.iterrows():
        team_name = str(item[team_column])
        raw_rating = float(item[elo_column])
        normalized = normalize_team_name(team_name)
        existing = db.scalar(
            select(ExternalTeamRating).where(
                and_(
                    ExternalTeamRating.source == "clubelo",
                    ExternalTeamRating.normalized_team_name == normalized,
                    ExternalTeamRating.rating_date == rating_date,
                )
            )
        )
        row = existing or ExternalTeamRating(
            source="clubelo",
            team_name=team_name,
            normalized_team_name=normalized,
            rating_date=rating_date,
            raw_rating=raw_rating,
            power_score_0_100=float(item.get("power_score_0_100", 0.0)),
            rank=int(item[rank_column]) if rank_column and not pd.isna(item[rank_column]) else int(index) + 1,
            country=str(item[country_column]) if country_column and not pd.isna(item[country_column]) else None,
        )
        row.raw_rating = raw_rating
        row.power_score_0_100 = float(item.get("power_score_0_100", 0.0))
        row.rank = int(item[rank_column]) if rank_column and not pd.isna(item[rank_column]) else int(index) + 1
        row.country = str(item[country_column]) if country_column and not pd.isna(item[country_column]) else None
        if existing is None:
            db.add(row)
        rows.append(row)
    db.commit()
    return rows


def latest_external_rating(
    db: Session,
    team_name: str,
    on_or_before: date,
    source: str = "clubelo",
) -> ExternalTeamRating | None:
    normalized = normalize_team_name(clubelo_name_for_team(team_name))
    return db.scalar(
        select(ExternalTeamRating)
        .where(
            and_(
                ExternalTeamRating.source == source,
                ExternalTeamRating.normalized_team_name == normalized,
                ExternalTeamRating.rating_date <= on_or_before,
            )
        )
        .order_by(ExternalTeamRating.rating_date.desc(), ExternalTeamRating.id.desc())
        .limit(1)
    )


def clubelo_feature_values(
    db: Session,
    home_team_name: str,
    away_team_name: str,
    on_or_before: date,
) -> dict[str, float | None]:
    home_rating = latest_external_rating(db, home_team_name, on_or_before)
    away_rating = latest_external_rating(db, away_team_name, on_or_before)
    home_raw = home_rating.raw_rating if home_rating else None
    away_raw = away_rating.raw_rating if away_rating else None
    home_power = home_rating.power_score_0_100 if home_rating else None
    away_power = away_rating.power_score_0_100 if away_rating else None
    return {
        "home_clubelo_rating": home_raw,
        "away_clubelo_rating": away_raw,
        "clubelo_rating_diff": (home_raw - away_raw) if home_raw is not None and away_raw is not None else None,
        "clubelo_rating_abs_diff": abs(home_raw - away_raw) if home_raw is not None and away_raw is not None else None,
        "home_clubelo_power_score": home_power,
        "away_clubelo_power_score": away_power,
        "clubelo_power_diff": (home_power - away_power) if home_power is not None and away_power is not None else None,
        "clubelo_power_abs_diff": abs(home_power - away_power) if home_power is not None and away_power is not None else None,
    }
