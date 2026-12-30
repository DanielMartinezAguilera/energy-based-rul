"""Request and response schemas of the API (validated by Pydantic)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CycleRecord(BaseModel):
    """One cycle of one unit: its number, operating conditions and sensors. The names depend on
    the model being served (GET /model/info lists them); other fields are ignored."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[str, Any]

    cycle: int = Field(ge=1, description="Cycle number, starting at 1")


class PredictRequest(BaseModel):
    engine_id: str | None = Field(None, max_length=100, description="Free identifier of the unit, echoed back")
    cycles: list[CycleRecord] = Field(
        min_length=1, max_length=1000, description="Whole history of the unit, from cycle 1 to the current cycle"
    )
    include_trajectory: bool = Field(False, description="Also return the prediction at every cycle")


class TrajectoryPoint(BaseModel):
    cycle: int
    rul: float
    rul_low: float
    rul_high: float
    health_indicator: float
    lambda_min: float


class PredictResponse(BaseModel):
    engine_id: str | None
    model_version: str
    rul: float = Field(description="Predicted remaining useful life at the last cycle, in cycles (capped at rul_max)")
    rul_low: float = Field(description="Lower limit of the prediction interval, in cycles")
    rul_high: float = Field(description="Upper limit of the interval; if it equals rul_max it means 'that or more'")
    interval_level: float = Field(description="Requested coverage of the interval, on average over units")
    last_cycle: int
    health_indicator: float = Field(description="Free-energy increase HI = F(v_t) - F(v_0); grows with degradation")
    lambda_min: float = Field(description="Minimum curvature of the free energy; <= 0 means an unstable state")
    alarm: bool = Field(description="Loss-of-convexity alarm: lambda_min <= 0 for several consecutive cycles")
    alarm_cycle: int | None = Field(description="Cycle at which the alarm fired")
    trajectory: list[TrajectoryPoint] | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None


class ModelInfo(BaseModel):
    model_version: str
    system: str
    dataset: str | None
    created_utc: str | None
    conditions: list[str]
    sensors: list[str]
    min_cycles: int
    rul_max: float
    gbrbm: dict
    regressor: dict
    intervals: dict
    test_metrics: dict
    versions: dict
