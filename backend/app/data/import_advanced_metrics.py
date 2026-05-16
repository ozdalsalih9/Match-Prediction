"""CSV import helpers for optional advanced football data."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import SessionLocal, create_db_and_tables
from app.data.normalization import normalize_team_name
from app.models.advanced_metrics import TeamAdvancedMatchMetric, TeamLineupSnapshot, TeamMarketValueSnapshot
from app.models.team import Team


def optional_float(row: dict[str, str], key: str) -> float | None:
    value = (row.get(key) or "").strip()
    return float(value) if value else None


def team_id_from_row(db: Session, row: dict[str, str]) -> int:
    if row.get("team_id"):
        return int(row["team_id"])
    team_name = (row.get("team_name") or "").strip()
    if not team_name:
        raise ValueError("CSV row requires team_id or team_name")
    team = db.scalar(select(Team).where(Team.normalized_name == normalize_team_name(team_name)))
    if not team:
        raise ValueError(f"Unknown team_name: {team_name}")
    return team.id


def import_team_advanced_metrics(db: Session, path: Path) -> int:
    imported = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            match_id = int(row["match_id"])
            team_id = team_id_from_row(db, row)
            source = (row.get("source") or "manual").strip()
            item = db.scalar(
                select(TeamAdvancedMatchMetric).where(
                    TeamAdvancedMatchMetric.match_id == match_id,
                    TeamAdvancedMatchMetric.team_id == team_id,
                    TeamAdvancedMatchMetric.source == source,
                )
            ) or TeamAdvancedMatchMetric(
                match_id=match_id,
                team_id=team_id,
                source=source,
            )
            item.xg = optional_float(row, "xg")
            item.xga = optional_float(row, "xga")
            item.xa = optional_float(row, "xa")
            item.ppda = optional_float(row, "ppda")
            item.box_touches = optional_float(row, "box_touches")
            item.shots_on_target_quality = optional_float(row, "shots_on_target_quality")
            db.add(item)
            imported += 1
    db.commit()
    return imported


def import_lineup_snapshots(db: Session, path: Path) -> int:
    imported = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            match_id = int(row["match_id"])
            team_id = team_id_from_row(db, row)
            source = (row.get("source") or "manual").strip()
            item = db.scalar(
                select(TeamLineupSnapshot).where(
                    TeamLineupSnapshot.match_id == match_id,
                    TeamLineupSnapshot.team_id == team_id,
                    TeamLineupSnapshot.source == source,
                )
            ) or TeamLineupSnapshot(
                match_id=match_id,
                team_id=team_id,
                source=source,
            )
            item.lineup_availability = optional_float(row, "lineup_availability")
            item.goalkeeper_rating = optional_float(row, "goalkeeper_rating")
            item.goalkeeper_clean_sheet_rate = optional_float(row, "goalkeeper_clean_sheet_rate")
            item.goalkeeper_xgot_prevented = optional_float(row, "goalkeeper_xgot_prevented")
            item.defense_rating = optional_float(row, "defense_rating")
            item.midfield_rating = optional_float(row, "midfield_rating")
            item.attack_rating = optional_float(row, "attack_rating")
            item.star_player_weight = optional_float(row, "star_player_weight")
            db.add(item)
            imported += 1
    db.commit()
    return imported


def import_market_values(db: Session, path: Path) -> int:
    imported = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            team_id = team_id_from_row(db, row)
            source = (row.get("source") or "manual").strip()
            snapshot_date = datetime.strptime(row["snapshot_date"], "%Y-%m-%d").date()
            item = db.scalar(
                select(TeamMarketValueSnapshot).where(
                    TeamMarketValueSnapshot.team_id == team_id,
                    TeamMarketValueSnapshot.source == source,
                    TeamMarketValueSnapshot.snapshot_date == snapshot_date,
                )
            ) or TeamMarketValueSnapshot(
                team_id=team_id,
                source=source,
                snapshot_date=snapshot_date,
            )
            item.market_value_eur = optional_float(row, "market_value_eur")
            item.team_quality_rating = optional_float(row, "team_quality_rating")
            db.add(item)
            imported += 1
    db.commit()
    return imported


def main() -> None:
    parser = argparse.ArgumentParser(description="Import optional advanced football metrics from CSV files.")
    parser.add_argument("--team-metrics-csv", type=Path)
    parser.add_argument("--lineups-csv", type=Path)
    parser.add_argument("--market-values-csv", type=Path)
    args = parser.parse_args()

    create_db_and_tables()
    total = 0
    with SessionLocal() as db:
        if args.team_metrics_csv:
            total += import_team_advanced_metrics(db, args.team_metrics_csv)
        if args.lineups_csv:
            total += import_lineup_snapshots(db, args.lineups_csv)
        if args.market_values_csv:
            total += import_market_values(db, args.market_values_csv)
    print(f"Imported {total} advanced metric rows")


if __name__ == "__main__":
    main()
