"""CLI for importing Football-Data.co.uk CSV files."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.database import SessionLocal, create_db_and_tables
from app.data import normalization as team_normalization
from app.data.football_data_parser import ParsedMatch, parse_football_data_csv
from app.data.normalization import normalize_team_name
from app.models.match import Match
from app.models.team import Team


ZIP_LEAGUE_NAMES = {
    "france": "F1",
    "laliga": "SP1",
    "seriea": "I1",
    "bundesliga": "D1",
    "premierleague": "E0",
    "superlig": "T1",
}


def get_or_create_team(db: Session, name: str) -> Team:
    name = canonical_team_name(name)
    normalized = normalize_team_name(name)
    team = db.scalar(select(Team).where(Team.normalized_name == normalized))
    if team:
        return team
    team = Team(name=name, normalized_name=normalized)
    db.add(team)
    db.flush()
    return team


def canonical_team_name(name: str) -> str:
    return team_normalization.canonical_team_name(name)


def import_matches(db: Session, matches: list[ParsedMatch], league: str, season: str) -> int:
    imported = 0
    for parsed in matches:
        home = get_or_create_team(db, parsed.home_team)
        away = get_or_create_team(db, parsed.away_team)
        existing = db.scalar(
            select(Match).where(
                Match.league == league,
                Match.season == season,
                Match.date == parsed.date,
                Match.home_team_id == home.id,
                Match.away_team_id == away.id,
            )
        )
        if existing:
            continue
        db.add(
            Match(
                league=league,
                season=season,
                date=parsed.date,
                home_team_id=home.id,
                away_team_id=away.id,
                home_goals=parsed.home_goals,
                away_goals=parsed.away_goals,
                result=parsed.result,
            )
        )
        imported += 1
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise
    return imported


def infer_season(matches: list[ParsedMatch]) -> str:
    first_date = min(match.date for match in matches)
    start_year = first_date.year if first_date.month >= 7 else first_date.year - 1
    return f"{start_year}-{start_year + 1}"


def import_zip_archive(db: Session, zip_path: Path, default_league: str | None = None) -> int:
    imported = 0
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".csv"):
                continue
            with archive.open(name) as source:
                temp_path = Path(name).name
                rows = source.read().decode("utf-8-sig", errors="replace")
            from io import StringIO
            import csv
            from app.data.football_data_parser import REQUIRED_COLUMNS, parse_match_date

            reader = csv.DictReader(StringIO(rows))
            if not REQUIRED_COLUMNS <= set(reader.fieldnames or []):
                raise ValueError(f"{zip_path}:{name} is missing required Football-Data columns")
            parsed: list[ParsedMatch] = []
            for line_number, row in enumerate(reader, start=2):
                if not row.get("HomeTeam") or not row.get("AwayTeam"):
                    continue
                try:
                    home_goals = int(row["FTHG"])
                    away_goals = int(row["FTAG"])
                    result = row["FTR"].strip().upper()
                    parsed.append(
                        ParsedMatch(
                            date=parse_match_date(row["Date"]),
                            home_team=row["HomeTeam"].strip(),
                            away_team=row["AwayTeam"].strip(),
                            home_goals=home_goals,
                            away_goals=away_goals,
                            result=result,
                            division=(row.get("Div") or default_league or "").strip() or None,
                        )
                    )
                except Exception as exc:
                    raise ValueError(f"Invalid row {line_number} in {zip_path}:{name}: {exc}") from exc
            if not parsed:
                continue
            league = parsed[0].division or default_league or ZIP_LEAGUE_NAMES.get(zip_path.stem.lower(), zip_path.stem)
            imported += import_matches(db, parsed, league=league, season=infer_season(parsed))
            print(f"Imported {temp_path} as league={league} season={infer_season(parsed)}")
    return imported


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Football-Data.co.uk CSV matches.")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--league")
    parser.add_argument("--season")
    args = parser.parse_args()

    create_db_and_tables()
    with SessionLocal() as db:
        if args.zip:
            imported = import_zip_archive(db, args.zip, default_league=args.league)
            print(f"Imported {imported} matches from {args.zip}")
            return
        if not args.csv or not args.league or not args.season:
            raise SystemExit("--csv requires --league and --season; or use --zip")
        parsed = parse_football_data_csv(args.csv)
        imported = import_matches(db, parsed, args.league, args.season)
        print(f"Imported {imported} matches from {args.csv}")


if __name__ == "__main__":
    main()
