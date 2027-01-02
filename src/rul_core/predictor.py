"""Prediction for ONE unit from its raw sensor history.

The output at cycle t only uses cycles <= t (apart from the reference state of the unit, the
mean of its first ``reference_cycles`` cycles, which is why that many cycles are required).

Data contract (one unit):
  * column ``cycle`` plus the conditions and sensors of the model; extra columns are ignored;
  * the history starts at cycle 1 (the first use of the unit: the reference state is built from
    it) and has no gaps. There is one row per cycle, or several readings of each cycle if the
    conditions are continuous;
  * at least ``reference_cycles`` cycles; no missing values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from energy_rul.physics import instability_alarms

from .features import UNIT_IN_THESIS, compute_features
from .healthy import UnknownRegimeError
from .model import Model


class InvalidHistoryError(ValueError):
    """The history of the unit does not satisfy the data contract."""


@dataclass
class Prediction:
    rul: float  # predicted RUL at the last cycle (cycles, capped at rul_max)
    rul_low: float  # limits of the prediction interval at the last cycle
    rul_high: float  # rul_max here means "rul_max cycles or more"
    interval_level: float  # requested coverage, e.g. 0.9
    last_cycle: int
    health_indicator: float  # HI = F(v_t) - F(v_0) at the last cycle
    lambda_min: float  # minimum curvature of the free energy at the last cycle
    alarm: bool  # loss-of-convexity alarm fired at some cycle
    alarm_cycle: int | None
    trajectory: pd.DataFrame  # per cycle: cycle, rul, rul_low, rul_high, health_indicator, lambda_min

    def as_dict(self, include_trajectory: bool = True) -> dict:
        d = {k: v for k, v in vars(self).items() if k != "trajectory"}
        if include_trajectory:
            d["trajectory"] = self.trajectory.to_dict(orient="records")
        return d


class Predictor:
    def __init__(self, model: Model):
        self.model, self.spec = model, model.spec

    def validate(self, history: pd.DataFrame) -> pd.DataFrame:
        required, n0 = self.spec.columns, self.spec.reference_cycles
        missing = [c for c in required if c not in history.columns]
        if missing:
            raise InvalidHistoryError(f"Missing columns: {missing}. The model needs {required}.")
        df = history[required].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(df.to_numpy(float)).all():
            cols = [c for c in required if not np.isfinite(df[c].to_numpy(float)).all()]
            raise InvalidHistoryError(f"Missing values or not numbers in {cols}.")
        df = df.sort_values("cycle").reset_index(drop=True)
        cycles = df["cycle"].to_numpy()
        if self.spec.continuous:
            cycles = np.unique(cycles)
        if len(cycles) < n0:
            raise InvalidHistoryError(
                f"At least {n0} cycles are needed (the reference state of the unit is "
                f"the mean of its first {n0} cycles); got {len(cycles)}."
            )
        if not np.array_equal(cycles, np.arange(1, len(cycles) + 1)):
            raise InvalidHistoryError(
                "Cycles must start at 1 and be consecutive with no repeats "
                f"(got {cycles[:5].tolist()} ... {cycles[-3:].tolist()})."
            )
        return df

    def predict(self, history: pd.DataFrame) -> Prediction:
        m = self.model
        df = self.validate(history).assign(unit=1)
        try:
            feat, _ = compute_features(df, self.spec, m.healthy, m.rbm)
        except UnknownRegimeError as e:
            raise InvalidHistoryError(str(e)) from e
        rul = np.clip(m.regressor.predict(feat[m.features]), 0, self.spec.rul_max)
        rul_low, rul_high = m.intervals.predict(rul)
        thesis = feat.rename(columns={"unit": UNIT_IN_THESIS, "rul": "RUL"})
        alarm = instability_alarms(thesis, self.spec.alarm_persistence).iloc[0]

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
            **{k: float(last[k]) for k in ("rul", "rul_low", "rul_high", "health_indicator", "lambda_min")},
            interval_level=m.intervals.level,
            last_cycle=int(last["cycle"]),
            alarm=bool(alarm["alarm"]),
            alarm_cycle=int(alarm["alarm_cycle"]) if alarm["alarm"] else None,
            trajectory=trajectory,
        )
