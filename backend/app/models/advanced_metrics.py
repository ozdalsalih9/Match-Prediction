"""Optional advanced football data snapshots for future providers."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import Date, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class TeamAdvancedMatchMetric(Base):
    __tablename__ = "team_advanced_match_metrics"
    __table_args__ = (UniqueConstraint("match_id", "team_id", "source", name="uq_team_advanced_metric"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), nullable=False, index=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(80), nullable=False, default="manual")
    xg: Mapped[float | None] = mapped_column(Float, nullable=True)
    xga: Mapped[float | None] = mapped_column(Float, nullable=True)
    xa: Mapped[float | None] = mapped_column(Float, nullable=True)
    ppda: Mapped[float | None] = mapped_column(Float, nullable=True)
    box_touches: Mapped[float | None] = mapped_column(Float, nullable=True)
    shots_on_target_quality: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)


class TeamLineupSnapshot(Base):
    __tablename__ = "team_lineup_snapshots"
    __table_args__ = (UniqueConstraint("match_id", "team_id", "source", name="uq_team_lineup_snapshot"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), nullable=False, index=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(80), nullable=False, default="manual")
    lineup_availability: Mapped[float | None] = mapped_column(Float, nullable=True)
    goalkeeper_rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    goalkeeper_clean_sheet_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    goalkeeper_xgot_prevented: Mapped[float | None] = mapped_column(Float, nullable=True)
    defense_rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    midfield_rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    attack_rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    star_player_weight: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)


class TeamMarketValueSnapshot(Base):
    __tablename__ = "team_market_value_snapshots"
    __table_args__ = (
        UniqueConstraint("team_id", "source", "snapshot_date", name="uq_team_market_value_snapshot"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(80), nullable=False)
    snapshot_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    market_value_eur: Mapped[float | None] = mapped_column(Float, nullable=True)
    team_quality_rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)


class InjuryFetchLog(Base):
    __tablename__ = "injury_fetch_logs"
    __table_args__ = (UniqueConstraint("source", "snapshot_date", name="uq_injury_fetch_log_source_date"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(80), nullable=False)
    snapshot_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="ok")
    results_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mapped_team_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)


class TeamInjurySnapshot(Base):
    __tablename__ = "team_injury_snapshots"
    __table_args__ = (UniqueConstraint("source", "team_id", "snapshot_date", name="uq_team_injury_snapshot"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(80), nullable=False)
    source_team_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    source_team_name: Mapped[str] = mapped_column(String(160), nullable=False)
    snapshot_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    league_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    league_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    season: Mapped[int | None] = mapped_column(Integer, nullable=True)
    missing_players_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    doubtful_players_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    injury_penalty: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
