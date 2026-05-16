"""FastAPI application entrypoint."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import compare, fixtures, matches, model, predictions, ratings, teams
from app.core.config import settings
from app.core.database import create_db_and_tables

app = FastAPI(
    title="Football Prediction MVP",
    description="Educational football match prediction API. No betting or gambling integration.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(teams.router)
app.include_router(matches.router)
app.include_router(fixtures.router)
app.include_router(compare.router)
app.include_router(predictions.router)
app.include_router(model.router)
app.include_router(ratings.router)


@app.on_event("startup")
def on_startup() -> None:
    create_db_and_tables()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
