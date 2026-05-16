"""Merge duplicated team rows caused by overlapping data sources."""

from __future__ import annotations

import argparse
import shutil
import sqlite3
from collections import defaultdict
from pathlib import Path

from app.data.normalization import canonical_team_name, normalize_team_name

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "backend" / "football_predictions.db"

LEAGUE_FAMILIES = {
    "EN": {"E0", "EN-1", "EN-2", "EN-3", "EN-4"},
    "ES": {"SP1", "ES-1", "ES-2"},
    "FR": {"F1", "F2", "FR-1", "FR-2"},
    "IT": {"I1", "I2", "IT-1", "IT-2"},
    "DE": {"D1", "D2", "DE-1", "DE-2", "DE-3", "DE-CUP"},
    "TR": {"T1", "TR-1", "TR-2"},
}

NON_DOMESTIC_LEAGUES = {"UEFA-CL", "WORLD-CUP", "COPA-L", "DEMO"}


def team_families(leagues: set[str]) -> set[str]:
    return {family for family, codes in LEAGUE_FAMILIES.items() if leagues & codes}


def league_set(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {item for item in raw.split(",") if item}


def compatible(left_leagues: set[str], right_leagues: set[str]) -> bool:
    left_families = team_families(left_leagues)
    right_families = team_families(right_leagues)
    if left_families and right_families:
        return bool(left_families & right_families)
    if left_families or right_families:
        other = right_leagues if left_families else left_leagues
        return bool(other) and other <= NON_DOMESTIC_LEAGUES
    return bool(left_leagues & right_leagues)


def canonical_key(name: str) -> str:
    return normalize_team_name(canonical_team_name(name))


def load_teams(connection: sqlite3.Connection) -> list[dict[str, object]]:
    rows = connection.execute(
        """
        SELECT t.id, t.name, t.normalized_name, COUNT(m.id) AS match_count,
               GROUP_CONCAT(DISTINCT m.league) AS leagues
        FROM teams t
        LEFT JOIN matches m ON m.home_team_id = t.id OR m.away_team_id = t.id
        GROUP BY t.id, t.name, t.normalized_name
        """
    ).fetchall()
    return [
        {
            "id": int(row[0]),
            "name": str(row[1]),
            "normalized_name": str(row[2]),
            "match_count": int(row[3]),
            "leagues": league_set(row[4]),
            "key": canonical_key(str(row[1])),
        }
        for row in rows
    ]


def connected_components(items: list[dict[str, object]]) -> list[list[dict[str, object]]]:
    remaining = list(items)
    components: list[list[dict[str, object]]] = []
    while remaining:
        seed = remaining.pop(0)
        component = [seed]
        changed = True
        while changed:
            changed = False
            for candidate in remaining[:]:
                if any(
                    compatible(set(candidate["leagues"]), set(member["leagues"]))
                    for member in component
                ):
                    component.append(candidate)
                    remaining.remove(candidate)
                    changed = True
        components.append(component)
    return components


def choose_survivor(component: list[dict[str, object]]) -> dict[str, object]:
    def score(item: dict[str, object]) -> tuple[int, int, int]:
        name = str(item["name"])
        canonical = canonical_team_name(name)
        exact_canonical = int(normalize_team_name(name) == normalize_team_name(canonical))
        return (exact_canonical, -len(name), int(item["match_count"]))

    return max(component, key=score)


def build_team_map(connection: sqlite3.Connection) -> tuple[dict[int, int], list[list[dict[str, object]]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for team in load_teams(connection):
        grouped[str(team["key"])].append(team)

    team_map: dict[int, int] = {}
    merge_groups: list[list[dict[str, object]]] = []
    for items in grouped.values():
        if len(items) < 2:
            continue
        for component in connected_components(items):
            if len(component) < 2:
                continue
            survivor = choose_survivor(component)
            survivor_id = int(survivor["id"])
            merge_groups.append(component)
            for item in component:
                team_id = int(item["id"])
                if team_id != survivor_id:
                    team_map[team_id] = survivor_id
    return team_map, merge_groups


def mapped_team_id(team_id: int, team_map: dict[int, int]) -> int:
    while team_id in team_map:
        team_id = team_map[team_id]
    return team_id


def merge_matches(connection: sqlite3.Connection, team_map: dict[int, int]) -> int:
    rows = connection.execute(
        "SELECT id, league, season, date, home_team_id, away_team_id, home_goals, away_goals, result FROM matches"
    ).fetchall()
    seen: dict[tuple[object, ...], int] = {}
    delete_ids: list[int] = []
    updates: list[tuple[int, int, int]] = []
    for row in rows:
        match_id, league, season, match_date, home_id, away_id, home_goals, away_goals, result = row
        new_home = mapped_team_id(int(home_id), team_map)
        new_away = mapped_team_id(int(away_id), team_map)
        key = (league, season, match_date, new_home, new_away)
        if key in seen:
            delete_ids.append(int(match_id))
            continue
        seen[key] = int(match_id)
        if new_home != home_id or new_away != away_id:
            updates.append((new_home, new_away, int(match_id)))

    if delete_ids:
        connection.executemany("DELETE FROM team_form WHERE match_id = ?", [(item,) for item in delete_ids])
        connection.executemany("DELETE FROM matches WHERE id = ?", [(item,) for item in delete_ids])
    if updates:
        connection.executemany(
            "UPDATE matches SET home_team_id = ?, away_team_id = ? WHERE id = ?",
            updates,
        )
    return len(delete_ids)


def remap_simple_foreign_keys(connection: sqlite3.Connection, team_map: dict[int, int]) -> None:
    for table, columns in {
        "predictions": ("home_team_id", "away_team_id"),
        "team_form": ("team_id",),
        "news": ("team_id",),
    }.items():
        for column in columns:
            connection.executemany(
                f"UPDATE {table} SET {column} = ? WHERE {column} = ?",
                [(survivor, duplicate) for duplicate, survivor in team_map.items()],
            )


def merge_standings(connection: sqlite3.Connection, team_map: dict[int, int]) -> int:
    rows = connection.execute(
        "SELECT id, league, season, team_id, position, points, played, goal_difference FROM standings"
    ).fetchall()
    seen: dict[tuple[object, ...], int] = {}
    delete_ids: list[int] = []
    updates: list[tuple[int, int]] = []
    for row in rows:
        standing_id, league, season, team_id, *_ = row
        new_team_id = mapped_team_id(int(team_id), team_map)
        key = (league, season, new_team_id)
        if key in seen:
            delete_ids.append(int(standing_id))
            continue
        seen[key] = int(standing_id)
        if new_team_id != team_id:
            updates.append((new_team_id, int(standing_id)))

    if delete_ids:
        connection.executemany("DELETE FROM standings WHERE id = ?", [(item,) for item in delete_ids])
    if updates:
        connection.executemany("UPDATE standings SET team_id = ? WHERE id = ?", updates)
    return len(delete_ids)


def delete_duplicate_teams(connection: sqlite3.Connection, team_map: dict[int, int]) -> None:
    connection.executemany("DELETE FROM teams WHERE id = ?", [(team_id,) for team_id in team_map])


def merge_duplicate_teams(db_path: Path, apply: bool, backup: bool) -> dict[str, object]:
    if backup and apply:
        backup_path = db_path.with_suffix(f".before-team-merge{db_path.suffix}")
        shutil.copy2(db_path, backup_path)

    connection = sqlite3.connect(db_path)
    try:
        connection.execute("PRAGMA foreign_keys = OFF")
        team_map, groups = build_team_map(connection)
        if not apply:
            return {
                "duplicate_teams": len(team_map),
                "merge_groups": [
                    [(item["id"], item["name"], sorted(item["leagues"])) for item in group]
                    for group in groups
                ],
            }

        with connection:
            deleted_matches = merge_matches(connection, team_map)
            remap_simple_foreign_keys(connection, team_map)
            deleted_standings = merge_standings(connection, team_map)
            delete_duplicate_teams(connection, team_map)
        return {
            "merged_teams": len(team_map),
            "merge_groups": len(groups),
            "deleted_duplicate_matches": deleted_matches,
            "deleted_duplicate_standings": deleted_standings,
        }
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge duplicated team rows in the SQLite database.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()
    result = merge_duplicate_teams(args.db, apply=args.apply, backup=not args.no_backup)
    print(result)


if __name__ == "__main__":
    main()
