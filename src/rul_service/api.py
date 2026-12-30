"""REST API of the RUL model. The system it monitors is whatever the saved model says.

Run locally:   uvicorn rul_service.api:app --reload      (from the src/ folder, or after pip install -e .)
Docs:          http://127.0.0.1:8000/docs

Configuration (environment variables):
  MODEL_DIR   folder of the saved model (default: <repo>/models/FD001)
  EXAMPLE     request shown in the docs (default: an FD001 test engine)
  LOG_LEVEL   INFO by default
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse

from rul_core.model import Model, ModelError
from rul_core.predictor import InvalidHistoryError, Predictor

from . import __version__
from .schemas import HealthResponse, ModelInfo, PredictRequest, PredictResponse

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models" / "FD001"))
EXAMPLE = Path(os.getenv("EXAMPLE", ROOT / "examples" / "fd001_test_engine_031.json"))

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rul_service")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model ONCE when the server starts, not on every request."""
    try:
        app.state.predictor = Predictor(Model.load(MODEL_DIR))
    except ModelError:
        log.exception("Could not load the model from %s", MODEL_DIR)
        app.state.predictor = None
    yield


app = FastAPI(
    title="RUL API",
    version=__version__,
    description="Remaining useful life with a prediction interval, health indicator and early-warning alarm "
    "from the sensor history of one unit, served from the energy-based model of my Master's thesis "
    "(Gaussian-Bernoulli RBM + gradient boosting).",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    log.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    return response


def _predictor() -> Predictor:
    p = app.state.predictor
    if p is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return p


def _example() -> dict:
    if not EXAMPLE.exists():
        return {}
    body = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    return {EXAMPLE.stem: {"summary": f"Example: {EXAMPLE.stem.replace('_', ' ')}", "value": body}}


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health():
    """Liveness check used by Docker and the hosting platform."""
    p = app.state.predictor
    return HealthResponse(
        status="ok" if p else "degraded",
        model_loaded=p is not None,
        model_version=p.model.metadata["model_version"] if p else None,
    )


@app.get("/model/info", response_model=ModelInfo, tags=["model"])
def model_info():
    """Which model is being served, how it was trained and how well it does on the test set."""
    p = _predictor()
    m, spec = p.model.metadata, p.spec
    return ModelInfo(
        model_version=m["model_version"],
        system=spec.name,
        dataset=m.get("dataset"),
        created_utc=m.get("created_utc"),
        conditions=list(spec.conditions),
        sensors=spec.sensors,
        min_cycles=spec.reference_cycles,
        rul_max=spec.rul_max,
        gbrbm=m.get("gbrbm", {}),
        regressor={k: v for k, v in m.get("regressor", {}).items() if k != "cv_grid"},
        intervals=p.model.intervals.summary(),
        test_metrics=m.get("test_metrics", {}),
        versions=m["versions"],
    )


@app.post("/predict", response_model=PredictResponse, tags=["model"])
def predict(request: Annotated[PredictRequest, Body(openapi_examples=_example())]):
    """Predict the remaining useful life of ONE unit from its whole sensor history."""
    p = _predictor()
    history = pd.DataFrame([c.model_dump() for c in request.cycles])
    try:
        result = p.predict(history)
    except InvalidHistoryError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return PredictResponse(
        engine_id=request.engine_id,
        model_version=p.model.metadata["model_version"],
        **result.as_dict(include_trajectory=request.include_trajectory),
    )
