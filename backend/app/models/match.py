"""Match, standings, and team form database models."""

from __future__ import annotations

from datetime import date

from sqlalchemy import Date, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class Match(Base):
    __tablename__ = "matches"
    __table_args__ = (
        UniqueConstraint("league", "season", "date", "home_team_id", "away_team_id", name="uq_match_identity"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    league: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    season: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    home_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), nullable=False, index=True)
    away_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), nullable=False, index=True)
    home_goals: Mapped[int] = mapped_column(Integer, nullable=False)
    away_goals: Mapped[int] = mapped_column(Integer, nullable=False)
    result: Mapped[str] = mapped_column(String(1), nullable=False)

    home_team = relationship("Team", foreign_keys=[home_team_id], back_populates="home_matches")
    away_team = relationship("Team", foreign_keys=[away_team_id], back_populates="away_matches")


class Standing(Base):
    __tablename__ = "standings"
    __table_args__ = (UniqueConstraint("league", "season", "team_id", name="uq_standing_identity"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    league: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    season: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), nullable=False, index=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    points: Mapped[int] = mapped_column(Integer, nullable=False)
    played: Mapped[int] = mapped_column(Integer, nullable=False)
    goal_difference: Mapped[int] = mapped_column(Integer, nullable=False)


class TeamForm(Base):
    __tablename__ = "team_form"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), nullable=False, index=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), nullable=False, index=True)
    last5_points: Mapped[float] = mapped_column(Float, nullable=False)
    last5_goals_for: Mapped[float] = mapped_column(Float, nullable=False)
    last5_goals_against: Mapped[float] = mapped_column(Float, nullable=False)
    win_rate_last5: Mapped[float] = mapped_column(Float, nullable=False)

