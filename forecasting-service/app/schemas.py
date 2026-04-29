"""Pydantic models for API responses."""

from typing import Any

from pydantic import BaseModel, Field


class ForecastPoint(BaseModel):
    week_start: str
    yhat: float


class ForecastResponse(BaseModel):
    state: str
    best_model: str
    horizon_weeks: int
    metrics: dict[str, Any] = Field(default_factory=dict)
    forecasts: list[ForecastPoint]


class HealthResponse(BaseModel):
    status: str
    registry_loaded: bool
    states_available: int
