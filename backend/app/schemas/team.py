"""Team API schemas."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class TeamRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    normalized_name: str
    country: str | None = None
    created_at: datetime


class TeamSearchResult(BaseModel):
    id: int
    name: str

