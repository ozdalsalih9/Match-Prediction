"""External team rating snapshots."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import Date, DateTime, Float, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class ExternalTeamRating(Base):
    __tablename__ = "external_team_ratings"
    __table_args__ = (
        UniqueConstraint("source", "normalized_team_name", "rating_date", name="uq_external_rating_source_team_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    team_name: Mapped[str] = mapped_column(String(160), nullable=False)
    normalized_team_name: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    rating_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    raw_rating: Mapped[float] = mapped_column(Float, nullable=False)
    power_score_0_100: Mapped[float] = mapped_column(Float, nullable=False)
    rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    country: Mapped[str | None] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
