"""ML model run metadata."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class ModelRun(Base):
    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_type: Mapped[str] = mapped_column(String(80), nullable=False)
    trained_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(160), nullable=False)
    accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    log_loss: Mapped[float] = mapped_column(Float, nullable=False)
    brier_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    calibration_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    confusion_matrix_json: Mapped[str] = mapped_column(Text, nullable=False)
    split_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    variant_metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    half_life_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    artifact_path: Mapped[str] = mapped_column(String(260), nullable=False)
