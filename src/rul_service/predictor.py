"""Prediction for ONE engine from its raw sensor history.

The features are built with the thesis functions themselves (``energy_rul.physics``), so the
served model computes exactly what was evaluated in the thesis. Everything is causal: the
output at cycle t only uses cycles <= t (apart from the engine's reference state v_0, the
mean of its first REFERENCE_CYCLES cycles, which is why that many cycles are required).

Data contract (one engine):
  * columns ``cycle``, ``op1``, ``op2``, ``op3`` and the sensors the model uses (s2, s3, ...);
    extra columns are ignored;
  * the history starts at cycle 1 (the engine's first flight: the reference state is built
    from it) and has no gaps or repeated cycles;
  * at least REFERENCE_CYCLES cycles; no missing values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from energy_rul.data import columns_v, columns_z
from energy_rul.physics import build_features, columns_for, filtered_state, instability_alarms, physical_quantities

from .bundle import ModelBundle
from .calibration import OP_COLUMNS, UnknownRegimeError


class InvalidHistoryError(ValueError):
    """The engine history does not satisfy the data contract."""


@dataclass
class Prediction:
    rul: float  # predicted RUL at the last cycle (cycles, capped at RUL_MAX)
    rul_low: float  # limits of the prediction interval at the last cycle
    rul_high: float  # RUL_MAX here means "RUL_MAX cycles or more"
    interval_level: float  # requested coverage, e.g. 0.9
    last_cycle: int
    health_indicator: float  # HI = F(v_t) - F(v_0) at the last cycle
    lambda_min: float  # minimum curvature of the free energy at the last cycle
    alarm: bool  # loss-of-convexity alarm fired at some cycle
    alarm_cycle: int | None
    trajectory: pd.DataFrame  # per cycle: cycle, rul, rul_low, rul_high, health_indicator, lambda_min

    def as_dict(self, include_trajectory: bool = True) -> dict:
        d = {
            "rul": self.rul,
            "rul_low": self.rul_low,
            "rul_high": self.rul_high,
            "interval_level": self.interval_level,
            "last_cycle": self.last_cycle,
            "health_indicator": self.health_indicator,
            "lambda_min": self.lambda_min,
            "alarm": self.alarm,
            "alarm_cycle": self.alarm_cycle,
        }
        if include_trajectory:
            d["trajectory"] = self.trajectory.to_dict(orient="records")
        return d


class Predictor:
    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle
        s = bundle.settings
        self.n0, self.span, self.persistence = s["REFERENCE_CYCLES"], s["SPAN_EWMA"], s["ALARM_PERSISTENCE"]
        self.rul_max = s["RUL_MAX"]
        self.required = ["cycle", *OP_COLUMNS, *bundle.sensors]

    # ------------------------------------------------------------------ validation
    def validate(self, history: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.required if c not in history.columns]
        if missing:
            raise InvalidHistoryError(f"Missing columns: {missing}. The model needs {self.required}.")
        df = history[self.required].copy()
        if df.isna().any().any():
            cols = df.columns[df.isna().any()].tolist()
            raise InvalidHistoryError(f"Missing values in {cols}.")
        df = df.sort_values("cycle").reset_index(drop=True)
        cycles = df["cycle"].to_numpy()
        if len(df) < self.n0:
            raise InvalidHistoryError(
                f"At least {self.n0} cycles are needed (the engine's reference state is "
                f"the mean of its first {self.n0} cycles); got {len(df)}."
            )
        if not np.array_equal(cycles, np.arange(1, len(df) + 1)):
            raise InvalidHistoryError(
                "Cycles must start at 1 and be consecutive with no repeats "
                f"(got {cycles[:5].tolist()} ... {cycles[-3:].tolist()})."
            )
        return df

    # ------------------------------------------------------------------ prediction
    def predict(self, history: pd.DataFrame) -> Prediction:
        b = self.bundle
        df = self.validate(history)
        S = b.sensors
        try:
            regime, z, v = b.calibration.transform(df)
        except UnknownRegimeError as e:
            raise InvalidHistoryError(str(e)) from e
        df[S] = df[S].astype(float)
        df["engine"], df["RUL"], df["regime"] = 1, np.nan, regime
        df[columns_z(S)] = z
        df[columns_v(S)] = v

        state = filtered_state(df, S, self.span)
        phys = physical_quantities(b.rbm, state)
        feat, groups = build_features(df, S, phys, b.rbm, self.n0, self.span)
        rul = np.clip(b.regressor.predict(feat[columns_for(groups, "hybrid")]), 0, self.rul_max)
        rul_low, rul_high = b.intervals.predict(rul)
        alarm = instability_alarms(feat, self.persistence).iloc[0]

        trajectory = pd.DataFrame(
            {
                "cycle": feat["cycle"].astype(int),
                "rul": rul,
                "rul_low": rul_low,
                "rul_high": rul_high,
                "health_indicator": feat["HI"],
                "lambda_min": feat["lambda_min"],
            }
        )
        last = trajectory.iloc[-1]
        return Prediction(
            rul=float(last["rul"]),
            rul_low=float(last["rul_low"]),
            rul_high=float(last["rul_high"]),
            interval_level=b.intervals.level,
            last_cycle=int(last["cycle"]),
            health_indicator=float(last["health_indicator"]),
            lambda_min=float(last["lambda_min"]),
            alarm=bool(alarm["alarm"]),
            alarm_cycle=int(alarm["alarm_cycle"]) if alarm["alarm"] else None,
            trajectory=trajectory,
        )
