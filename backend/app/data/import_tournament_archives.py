"""Import tournament and football.json datasets from local zip archives."""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from datetime import date, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.database import SessionLocal, create_db_and_tables
from app.data.football_data_parser import ParsedMatch
from app.data.import_csv import canonical_team_name, import_matches


MONTHS = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}

MONTH_ALIASES = {
    **MONTHS,
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}


def result_for(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "H"
    if home_goals < away_goals:
        return "A"
    return "D"


def clean_worldcup_team_name(name: str) -> str:
    return re.sub(r"^a\.e\.t\.\s*(?:\([^)]+\),?\s*)?(?:\d+-\d+\s+pen\.\s*)?", "", name).strip()


def parse_json_match_file(payload: dict[str, object], league: str, season: str) -> list[ParsedMatch]:
    rows: list[ParsedMatch] = []
    for item in payload.get("matches", []):
        if not isinstance(item, dict):
            continue
        score = item.get("score")
        if not isinstance(score, dict) or "ft" not in score:
            continue
        ft = score["ft"]
        if not isinstance(ft, list) or len(ft) != 2 or ft[0] is None or ft[1] is None:
            continue
        match_date = datetime.strptime(str(item["date"]), "%Y-%m-%d").date()
        home_goals = int(ft[0])
        away_goals = int(ft[1])
        rows.append(
            ParsedMatch(
                date=match_date,
                home_team=canonical_team_name(str(item["team1"])),
                away_team=canonical_team_name(str(item["team2"])),
                home_goals=home_goals,
                away_goals=away_goals,
                result=result_for(home_goals, away_goals),
                division=league,
            )
        )
    return rows


def import_football_json_zip(db: Session, zip_path: Path, competitions_only: bool = False) -> int:
    imported = 0
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not name.endswith(".json"):
                continue
            parts = name.split("/")
            if len(parts) < 3:
                continue
            season = parts[-2]
            code = Path(parts[-1]).stem
            if competitions_only and not code.startswith("uefa."):
                continue
            league = code.upper().replace(".", "-")
            with archive.open(name) as handle:
                payload = json.loads(handle.read().decode("utf-8"))
            matches = parse_json_match_file(payload, league=league, season=season)
            if not matches:
                continue
            count = import_matches(db, matches, league=league, season=season)
            imported += count
            print(f"Imported {count} from {name} as league={league} season={season}")
    return imported


def season_year_from_champions_path(name: str) -> int | None:
    match = re.search(r"/(\d{4})-\d{2}/", name)
    return int(match.group(1)) if match else None


def parse_champions_txt(text: str, season_start: int) -> list[ParsedMatch]:
    rows: list[ParsedMatch] = []
    current_date: date | None = None
    date_pattern = re.compile(r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})/(\d{1,2})(?:\s+(\d{4}))?")
    score_pattern = re.compile(r"^\s*(?:\d{1,2}\.\d{2}\s+)?(.+?)\s+v\s+(.+?)\s+(\d+)-(\d+)(?:\s|$)")
    for line in text.splitlines():
        date_match = date_pattern.search(line)
        if date_match:
            month = MONTHS[date_match.group(1)]
            day = int(date_match.group(2))
            year = int(date_match.group(3)) if date_match.group(3) else season_start + (1 if month <= 6 else 0)
            current_date = date(year, month, day)
            continue
        score_match = score_pattern.match(line)
        if not score_match or current_date is None:
            continue
        home_goals = int(score_match.group(3))
        away_goals = int(score_match.group(4))
        rows.append(
            ParsedMatch(
                date=current_date,
                home_team=canonical_team_name(score_match.group(1).strip()),
                away_team=canonical_team_name(score_match.group(2).strip()),
                home_goals=home_goals,
                away_goals=away_goals,
                result=result_for(home_goals, away_goals),
                division="UEFA-CL",
            )
        )
    return rows


def import_champions_league_zip(db: Session, zip_path: Path) -> int:
    imported = 0
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not name.endswith("/cl.txt"):
                continue
            season_start = season_year_from_champions_path(name)
            if season_start is None:
                continue
            season = f"{season_start}-{season_start + 1}"
            text = archive.read(name).decode("utf-8", errors="replace")
            matches = parse_champions_txt(text, season_start)
            count = import_matches(db, matches, league="UEFA-CL", season=season)
            imported += count
            print(f"Imported {count} from {name} as UEFA-CL {season}")
    return imported


def worldcup_year_from_path(name: str) -> int | None:
    match = re.search(r"/(\d{4})--", name)
    return int(match.group(1)) if match else None


def parse_worldcup_txt(text: str, year: int) -> list[ParsedMatch]:
    rows: list[ParsedMatch] = []
    current_date: date | None = None
    weekday_month_day_pattern = re.compile(
        r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]+)\s+(\d{1,2})\b"
    )
    day_month_pattern = re.compile(r"^\s*(\d{1,2})\s+([A-Z][a-z]+)\b")
    month_day_pattern = re.compile(r"^\s*([A-Z][a-z]+)\s+(\d{1,2})\b")
    team_v_team_pattern = re.compile(
        r"^\s*(?:\d{1,2}:\d{2}\s+)?(?:UTC[+-]\d+\s+)?(.+?)\s+v\s+(.+?)\s+(\d+)-(\d+)(?:\s+\([^)]+\))?(?:\s+@|$)"
    )
    team_score_team_pattern = re.compile(
        r"^\s*(?:\d{1,2}:\d{2}\s+)?(?:UTC[+-]\d+\s+)?(.+?)\s+(\d+)-(\d+)(?:\s+\([^)]+\))?\s+(.+?)(?:\s+@|$)"
    )
    for line in text.splitlines():
        working_line = line
        date_match = weekday_month_day_pattern.match(working_line)
        if date_match and date_match.group(1) in MONTH_ALIASES:
            month = MONTH_ALIASES[date_match.group(1)]
            current_date = date(year, month, int(date_match.group(2)))
            working_line = working_line[date_match.end() :]
        else:
            date_match = day_month_pattern.match(working_line)
            if date_match and date_match.group(2) in MONTH_ALIASES:
                month = MONTH_ALIASES[date_match.group(2)]
                current_date = date(year, month, int(date_match.group(1)))
                working_line = working_line[date_match.end() :]
            else:
                date_match = month_day_pattern.match(working_line)
                if date_match and date_match.group(1) in MONTH_ALIASES:
                    month = MONTH_ALIASES[date_match.group(1)]
                    current_date = date(year, month, int(date_match.group(2)))
                    working_line = working_line[date_match.end() :]
        if current_date is None:
            continue
        score_match = team_v_team_pattern.match(working_line)
        if score_match:
            home_team = score_match.group(1)
            away_team = score_match.group(2)
            home_goals = int(score_match.group(3))
            away_goals = int(score_match.group(4))
        else:
            score_match = team_score_team_pattern.match(working_line)
            if not score_match:
                continue
            home_team = score_match.group(1)
            away_team = score_match.group(4)
            home_goals = int(score_match.group(2))
            away_goals = int(score_match.group(3))
        rows.append(
            ParsedMatch(
                date=current_date,
                home_team=canonical_team_name(clean_worldcup_team_name(home_team)),
                away_team=canonical_team_name(clean_worldcup_team_name(away_team)),
                home_goals=home_goals,
                away_goals=away_goals,
                result=result_for(home_goals, away_goals),
                division="WORLD-CUP",
            )
        )
    return rows


def import_worldcup_zip(db: Session, zip_path: Path) -> int:
    imported = 0
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not name.endswith("/cup.txt"):
                continue
            year = worldcup_year_from_path(name)
            if year is None or year > date.today().year:
                continue
            text = archive.read(name).decode("utf-8", errors="replace")
            matches = parse_worldcup_txt(text, year)
            count = import_matches(db, matches, league="WORLD-CUP", season=str(year))
            imported += count
            print(f"Imported {count} from {name} as WORLD-CUP {year}")
    return imported


def main() -> None:
    parser = argparse.ArgumentParser(description="Import tournament datasets.")
    parser.add_argument("--worldcup-zip", type=Path)
    parser.add_argument("--champions-zip", type=Path)
    parser.add_argument("--football-json-zip", type=Path)
    parser.add_argument("--football-json-competitions-only", action="store_true")
    args = parser.parse_args()

    create_db_and_tables()
    total = 0
    with SessionLocal() as db:
        if args.worldcup_zip:
            total += import_worldcup_zip(db, args.worldcup_zip)
        if args.champions_zip:
            total += import_champions_league_zip(db, args.champions_zip)
        if args.football_json_zip:
            total += import_football_json_zip(db, args.football_json_zip, args.football_json_competitions_only)
    print(f"Imported {total} tournament/json matches")


if __name__ == "__main__":
    main()
