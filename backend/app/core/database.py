"""SQLAlchemy engine, session, and table creation helpers."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings

connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_db_and_tables() -> None:
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    migrate_sqlite_model_runs()


def migrate_sqlite_model_runs() -> None:
    if not settings.database_url.startswith("sqlite"):
        return
    columns = {
        "brier_score": "FLOAT",
        "calibration_json": "TEXT",
        "split_summary_json": "TEXT",
        "variant_metrics_json": "TEXT",
        "half_life_days": "INTEGER",
    }
    with engine.begin() as connection:
        existing = {row[1] for row in connection.execute(text("PRAGMA table_info(model_runs)"))}
        for column_name, column_type in columns.items():
            if column_name not in existing:
                connection.execute(text(f"ALTER TABLE model_runs ADD COLUMN {column_name} {column_type}"))
