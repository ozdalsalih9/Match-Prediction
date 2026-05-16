"""Import multiple Football-Data zip archives in one command."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.core.database import SessionLocal, create_db_and_tables
from app.data.import_csv import import_zip_archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Import multiple Football-Data zip archives.")
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()

    create_db_and_tables()
    total = 0
    with SessionLocal() as db:
        for archive in args.archives:
            total += import_zip_archive(db, archive)
    print(f"Imported {total} matches from {len(args.archives)} archives")


if __name__ == "__main__":
    main()

