"""Model metrics endpoint."""

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.errors import not_found
from app.models.model_run import ModelRun
from app.schemas.metrics import ModelMetricsResponse

router = APIRouter(prefix="/model", tags=["model"])


@router.get("/metrics", response_model=ModelMetricsResponse)
def metrics(db: Session = Depends(get_db)) -> ModelMetricsResponse:
    run = db.scalar(select(ModelRun).order_by(ModelRun.trained_at.desc(), ModelRun.id.desc()).limit(1))
    if not run:
        raise not_found("No model metrics found. Train a model first.")
    return ModelMetricsResponse.model_validate(run)

