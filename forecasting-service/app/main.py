"""
Production-style FastAPI service: serves precomputed forecasts from training artifacts.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, Response

from app.schemas import ForecastPoint, ForecastResponse, HealthResponse
from src.config import settings


REGISTRY: dict | None = None


def load_registry() -> dict | None:
    path = settings.artifacts_dir / "registry.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global REGISTRY
    REGISTRY = load_registry()
    yield


app = FastAPI(title=settings.api_title, version=settings.api_version, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_state_key(states: dict, state: str) -> str | None:
    """Exact match, then case-insensitive match for URLs like /forecast/california."""
    if state in states:
        return state
    lower = state.strip().lower()
    for k in states:
        if k.lower() == lower:
            return k
    return None


@app.get("/")
def root():
    """Opening http://host:8000/ sends the browser to Swagger UI."""
    return RedirectResponse(url="/docs", status_code=302)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Stops browsers from logging 404 when requesting a missing favicon."""
    return Response(status_code=204)


@app.get("/health", response_model=HealthResponse)
def health():
    global REGISTRY
    if REGISTRY is None:
        REGISTRY = load_registry()
    n = len(REGISTRY["states"]) if REGISTRY and "states" in REGISTRY else 0
    return HealthResponse(
        status="ok",
        registry_loaded=REGISTRY is not None,
        states_available=n,
    )


@app.post("/admin/reload-registry")
def reload_registry():
    """Reload registry.json after a training run (no auth — add API key in production)."""
    global REGISTRY
    REGISTRY = load_registry()
    if REGISTRY is None:
        raise HTTPException(404, "registry.json not found — run training first")
    return {"reloaded": True, "states": len(REGISTRY.get("states", {}))}


@app.get("/v1/states")
def list_states():
    global REGISTRY
    if REGISTRY is None:
        REGISTRY = load_registry()
    if not REGISTRY or "states" not in REGISTRY:
        raise HTTPException(503, "No registry — train models and ensure artifacts/registry.json exists")
    return {"states": sorted(REGISTRY["states"].keys())}


@app.get("/v1/forecast/{state}", response_model=ForecastResponse)
def get_forecast(state: str):
    global REGISTRY
    if REGISTRY is None:
        REGISTRY = load_registry()
    if not REGISTRY or "states" not in REGISTRY:
        raise HTTPException(503, "No registry available")

    states = REGISTRY["states"]
    key = _resolve_state_key(states, state)
    if key is None:
        raise HTTPException(404, f"Unknown state: {state}")

    row = states[key]
    weeks = row.get("future_week_starts") or []
    yhat = row.get("forecast_yhat") or []
    pts = [ForecastPoint(week_start=w, yhat=float(v)) for w, v in zip(weeks, yhat)]

    return ForecastResponse(
        state=key,
        best_model=row.get("best_model", "unknown"),
        horizon_weeks=len(pts),
        metrics=row.get("metrics", {}),
        forecasts=pts,
    )


@app.get("/v1/compare/{state}")
def compare_models(state: str):
    """Return validation RMSE for all models and stored multi-model future tracks."""
    global REGISTRY
    if REGISTRY is None:
        REGISTRY = load_registry()
    if not REGISTRY or "states" not in REGISTRY:
        raise HTTPException(503, "No registry available")
    key = _resolve_state_key(REGISTRY["states"], state)
    if key is None:
        raise HTTPException(404, f"Unknown state: {state}")
    row = REGISTRY["states"][key]
    return {
        "state": key,
        "best_model": row.get("best_model"),
        "metrics": row.get("metrics"),
        "future_forecasts_by_model": row.get("future_forecasts_by_model"),
    }
