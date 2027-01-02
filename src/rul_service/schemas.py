"""Request and response schemas of the API (validated by Pydantic)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CycleRecord(BaseModel):
    """One flight cycle of one engine, as in the NASA C-MAPSS files. All 21 sensors are
    accepted; only the ones the model uses are required (see GET /model/info)."""

    model_config = ConfigDict(extra="ignore")

    cycle: int = Field(ge=1, description="Cycle number, starting at 1")
    op1: float = Field(description="Operating setting 1 (altitude)")
    op2: float = Field(description="Operating setting 2 (Mach number)")
    op3: float = Field(description="Operating setting 3 (throttle resolver angle)")
    s1: float | None = None
    s2: float | None = None
    s3: float | None = None
    s4: float | None = None
    s5: float | None = None
    s6: float | None = None
    s7: float | None = None
    s8: float | None = None
    s9: float | None = None
    s10: float | None = None
    s11: float | None = None
    s12: float | None = None
    s13: float | None = None
    s14: float | None = None
    s15: float | None = None
    s16: float | None = None
    s17: float | None = None
    s18: float | None = None
    s19: float | None = None
    s20: float | None = None
    s21: float | None = None


class PredictRequest(BaseModel):
    engine_id: str | None = Field(None, max_length=100, description="Free identifier, echoed back")
    cycles: list[CycleRecord] = Field(
        min_length=1, max_length=1000, description="Whole history of the engine, from cycle 1 to the current cycle"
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
    rul: float = Field(description="Predicted remaining useful life at the last cycle, in cycles (capped at 125)")
    rul_low: float = Field(description="Lower limit of the prediction interval, in cycles")
    rul_high: float = Field(description="Upper limit of the prediction interval; 125 means '125 cycles or more'")
    interval_level: float = Field(description="Requested coverage of the interval, on average over engines")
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
    dataset: str
    created_utc: str
    sensors: list[str]
    min_cycles: int
    rul_max: int
    gbrbm: dict
    regressor: dict
    intervals: dict
    test_metrics: dict
    versions: dict
