"""Model metrics schemas."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class ModelMetricsResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_type: str
    trained_at: datetime
    dataset_name: str
    accuracy: float
    log_loss: float
    brier_score: float | None = None
    calibration_json: str | None = None
    confusion_matrix_json: str
    split_summary_json: str | None = None
    variant_metrics_json: str | None = None
    half_life_days: int | None = None
    artifact_path: str
