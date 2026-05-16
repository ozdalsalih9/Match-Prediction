"""Seed a deterministic demo dataset for local MVP testing."""

from __future__ import annotations

from datetime import date, timedelta

from app.core.database import SessionLocal, create_db_and_tables
from app.data.football_data_parser import ParsedMatch
from app.data.import_csv import import_matches

TEAMS = ["Arsenal", "Chelsea", "Liverpool", "Manchester City", "Tottenham", "Newcastle"]


def result_for(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "H"
    if home_goals < away_goals:
        return "A"
    return "D"


def build_demo_matches() -> list[ParsedMatch]:
    matches: list[ParsedMatch] = []
    current = date(2024, 8, 10)
    for round_index in range(6):
        for home_index, home in enumerate(TEAMS):
            away = TEAMS[(home_index + round_index + 1) % len(TEAMS)]
            if home == away:
                continue
            home_goals = (home_index + round_index) % 4
            away_goals = (home_index * 2 + round_index) % 3
            matches.append(
                ParsedMatch(
                    date=current,
                    home_team=home,
                    away_team=away,
                    home_goals=home_goals,
                    away_goals=away_goals,
                    result=result_for(home_goals, away_goals),
                )
            )
            current += timedelta(days=3)
    return matches


def main() -> None:
    create_db_and_tables()
    with SessionLocal() as db:
        imported = import_matches(db, build_demo_matches(), league="DEMO", season="2024-2025")
    print(f"Seeded {imported} demo matches")


if __name__ == "__main__":
    main()

