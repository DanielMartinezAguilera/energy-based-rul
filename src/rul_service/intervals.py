"""Prediction intervals for the RUL by conformal calibration, grouped by engine.

The point model is not changed. The interval is built from its errors on engines it has not
seen, taken from cross-validation on the TRAINING set (whole engines, never single rows):

  r = RUL_true - RUL_predicted        (RUL capped at RUL_MAX, as in the thesis)
  interval = [prediction + lower quantile of r, prediction + upper quantile of r]

Three points matter:

* **Engines are the independent units, cycles are not.** Two cycles of one engine have almost
  the same error, so counting each cycle as one observation would claim far more evidence
  than there is. Every engine gets the same total weight 1 / (G + 1), shared among its
  cycles, and the remaining 1 / (G + 1) stands for the new engine (hierarchical conformal
  prediction, Lee, Barber and Willett, arXiv:2306.06342).
* **The error depends on the prediction.** It is small close to failure and large in mid-life,
  so the quantiles are computed separately for each band of PREDICTED RUL (Mondrian
  conformal prediction). The band is known when predicting; the true RUL is not.
* **Each tail has its own quantile** (alpha / 2 each), because a late prediction and an early
  one do not have the same cost. The lower limit alone is a bound with level 1 - alpha / 2.

What is guaranteed: approximately the requested coverage ON AVERAGE over engines like those of
training. It is not a guarantee for one given engine, nor for a new failure mode. The final
model is refitted on all the engines, so the exact finite-sample theorem does not apply and
the coverage must be measured on the test set (scripts/evaluate_intervals.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from energy_rul.config import CFG
from energy_rul.regression import new_regressor, target

# Bands of predicted RUL, in cycles. The last one includes RUL_MAX.
BANDS = (0.0, 25.0, 50.0, 75.0, 100.0, 125.0)


def grouped_upper_quantile(scores: np.ndarray, groups: np.ndarray, level: float) -> float:
    """Smallest q such that the engine-weighted share of scores <= q reaches ``level``.

    Each of the G groups weighs 1 / (G + 1) in total and the unseen group has its weight at
    +infinity. Returns inf when there are too few groups for the level (G < level / (1 - level)).
    """
    scores, groups = np.asarray(scores, float), np.asarray(groups)
    if len(scores) == 0:
        return np.inf
    _, code, size = np.unique(groups, return_inverse=True, return_counts=True)
    weight = 1.0 / ((len(size) + 1) * size[code])
    order = np.argsort(scores, kind="stable")
    reached = np.cumsum(weight[order]) >= level - 1e-12
    return float(scores[order][np.argmax(reached)]) if reached.any() else np.inf


def fold_of_engine(engine) -> np.ndarray:
    """Cross-validation fold of each row: the grouped folds of the thesis (whole engines)."""
    engine = np.asarray(engine)
    fold = np.empty(len(engine), int)
    for k, (_, va) in enumerate(GroupKFold(CFG["FOLDS_CV"]).split(engine, groups=engine)):
        fold[va] = k
    return fold


def calibration_rows(feat: pd.DataFrame) -> np.ndarray:
    """Rows used to calibrate: from 1/4 of the life of each engine to its failure, the same
    range in which the thesis cuts the validation engines to imitate the test set."""
    g = feat.groupby("engine")["cycle"]
    return (g.cumcount() >= g.transform("size") // 4).to_numpy()


@dataclass
class IntervalCalibration:
    """Limits of the error r = true - predicted for each band of predicted RUL."""

    alpha: float
    rul_max: float
    edges: np.ndarray  # (B + 1,)
    lower: np.ndarray  # (B,)  usually negative
    upper: np.ndarray  # (B,)  usually positive
    n_engines: np.ndarray  # (B,)  engines behind each band

    @property
    def level(self) -> float:
        return 1.0 - self.alpha

    @classmethod
    def fit(cls, pred, true, engine, alpha: float, rul_max: float, edges=BANDS) -> IntervalCalibration:
        """``pred`` must be out-of-fold predictions: the model must not have seen the engine."""
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        pred, engine = np.asarray(pred, float), np.asarray(engine)
        edges = np.asarray(edges, float)
        r = np.minimum(np.asarray(true, float), rul_max) - pred
        band = cls._band(pred, edges)
        lower, upper, n = [], [], []
        for b in range(len(edges) - 1):
            i = band == b
            upper.append(grouped_upper_quantile(r[i], engine[i], 1 - alpha / 2))
            lower.append(-grouped_upper_quantile(-r[i], engine[i], 1 - alpha / 2))
            n.append(len(np.unique(engine[i])))
        # With too few engines the limit is infinite: rul_max is just as uninformative, and finite.
        lower, upper = np.clip(lower, -rul_max, rul_max), np.clip(upper, -rul_max, rul_max)
        return cls(float(alpha), float(rul_max), edges, lower, upper, np.array(n))

    @staticmethod
    def _band(pred: np.ndarray, edges: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, len(edges) - 2)

    def predict(self, pred) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper limits for each prediction, inside [0, rul_max] and containing it.

        An upper limit equal to ``rul_max`` means "rul_max cycles or more"."""
        pred = np.asarray(pred, float)
        b = self._band(pred, self.edges)
        low = np.clip(pred + self.lower[b], 0, self.rul_max)
        high = np.clip(pred + self.upper[b], 0, self.rul_max)
        return np.minimum(low, pred), np.maximum(high, pred)

    # ------------------------------------------------------------------ I/O
    def summary(self) -> dict:
        """What GET /model/info says about the intervals."""
        return {
            "level": self.level,
            "bands_of_predicted_rul": self.edges.tolist(),
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
        }

    def save(self, path: Path) -> None:
        d = {
            "method": "engine-grouped conformal calibration by band of predicted RUL",
            "alpha": self.alpha,
            "rul_max": self.rul_max,
            "edges": self.edges.tolist(),
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "n_engines": self.n_engines.tolist(),
        }
        Path(path).write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> IntervalCalibration:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        arrays = (np.asarray(d[k], float) for k in ("edges", "lower", "upper"))
        return cls(d["alpha"], d["rul_max"], *arrays, np.asarray(d["n_engines"], int))


def calibrate_intervals(feat: pd.DataFrame, cols: list[str], params: dict, seed: int, alpha: float):
    """Limits for the thesis regressor, from its out-of-fold predictions on the training set."""
    y, fold = target(feat["RUL"]), fold_of_engine(feat["engine"])
    pred = np.empty(len(feat))
    for k in np.unique(fold):
        model = new_regressor("hybrid", seed, params).fit(feat.loc[fold != k, cols], y[fold != k])
        pred[fold == k] = np.clip(model.predict(feat.loc[fold == k, cols]), 0, CFG["RUL_MAX"])
    i = calibration_rows(feat)
    return IntervalCalibration.fit(pred[i], y[i], feat["engine"].to_numpy()[i], alpha, CFG["RUL_MAX"])
