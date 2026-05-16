"""Parser for Football-Data.co.uk CSV match files."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path


REQUIRED_COLUMNS = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}


@dataclass(frozen=True)
class ParsedMatch:
    date: date
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    result: str
    division: str | None = None


def parse_match_date(value: str) -> date:
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unsupported date format: {value}")


def parse_football_data_csv(path: Path) -> list[ParsedMatch]:
    rows: list[ParsedMatch] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        for line_number, row in enumerate(reader, start=2):
            if not row.get("HomeTeam") or not row.get("AwayTeam"):
                continue
            try:
                home_goals = int(row["FTHG"])
                away_goals = int(row["FTAG"])
                result = row["FTR"].strip().upper()
                if result not in {"H", "D", "A"}:
                    raise ValueError(f"Unsupported result: {result}")
                rows.append(
                    ParsedMatch(
                        date=parse_match_date(row["Date"]),
                        home_team=row["HomeTeam"].strip(),
                        away_team=row["AwayTeam"].strip(),
                        home_goals=home_goals,
                        away_goals=away_goals,
                        result=result,
                        division=(row.get("Div") or "").strip() or None,
                    )
                )
            except Exception as exc:
                raise ValueError(f"Invalid CSV row {line_number}: {exc}") from exc
    return rows
