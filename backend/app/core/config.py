"""Environment-based application settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./football_predictions.db")
    model_path: str = os.getenv("MODEL_PATH", "../models/match_result_model.joblib")
    score_model_path: str = os.getenv("SCORE_MODEL_PATH", "../models/score_model.joblib")
    football_data_api_token: str = os.getenv("FOOTBALL_DATA_API_TOKEN", "")
    football_data_api_base_url: str = os.getenv("FOOTBALL_DATA_API_BASE_URL", "https://api.football-data.org/v4")
    api_football_api_key: str = os.getenv("API_FOOTBALL_API_KEY", "")
    api_football_base_url: str = os.getenv("API_FOOTBALL_BASE_URL", "https://v3.football.api-sports.io")
    enable_api_football_injury_refresh_on_train: bool = (
        os.getenv("ENABLE_API_FOOTBALL_INJURY_REFRESH_ON_TRAIN", "false").lower() == "true"
    )
    api_football_max_training_injury_requests: int = int(os.getenv("API_FOOTBALL_MAX_TRAINING_INJURY_REQUESTS", "5"))
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1")
    enable_llm: bool = os.getenv("ENABLE_LLM", "false").lower() == "true"
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "BACKEND_CORS_ORIGINS",
            ",".join(
                [
                    "http://localhost:5173",
                    "http://127.0.0.1:5173",
                    "http://localhost:5174",
                    "http://127.0.0.1:5174",
                    "http://localhost:5175",
                    "http://127.0.0.1:5175",
                ]
            ),
        ).split(",")
        if origin.strip()
    )

    @property
    def resolved_model_path(self) -> Path:
        return Path(self.model_path).resolve()

    @property
    def resolved_score_model_path(self) -> Path:
        return Path(self.score_model_path).resolve()


settings = Settings()
