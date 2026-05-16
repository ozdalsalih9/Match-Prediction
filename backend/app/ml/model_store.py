"""Model artifact load/save helpers."""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache
from typing import Any

import joblib

from app.core.config import settings


def model_path() -> Path:
    path = settings.resolved_model_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_model(payload: dict[str, Any]) -> Path:
    path = model_path()
    joblib.dump(payload, path)
    load_model.cache_clear()
    return path


def candidate_model_path() -> Path:
    path = model_path()
    return path.with_name(f"{path.stem}.candidate{path.suffix}")


def save_candidate_model(payload: dict[str, Any]) -> Path:
    path = candidate_model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)
    return path


@lru_cache(maxsize=1)
def load_model() -> dict[str, Any] | None:
    path = model_path()
    if not path.exists():
        return None
    return joblib.load(path)


def score_model_path() -> Path:
    path = settings.resolved_score_model_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def candidate_score_model_path() -> Path:
    path = score_model_path()
    return path.with_name(f"{path.stem}.candidate{path.suffix}")


def save_score_model(payload: dict[str, Any]) -> Path:
    path = score_model_path()
    joblib.dump(payload, path)
    load_score_model.cache_clear()
    return path


def save_candidate_score_model(payload: dict[str, Any]) -> Path:
    path = candidate_score_model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)
    return path


@lru_cache(maxsize=1)
def load_score_model() -> dict[str, Any] | None:
    path = score_model_path()
    if not path.exists():
        return None
    return joblib.load(path)
