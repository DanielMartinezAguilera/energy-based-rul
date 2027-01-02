"""Prediction intervals for the RUL by conformal calibration, grouped by unit.

The point model is not changed. The interval is built from its errors on units it has not
seen, taken from cross-validation on the TRAINING set (whole units, never single rows):

  r = RUL_true - RUL_predicted        (RUL capped at rul_max)
  interval = [prediction + lower quantile of r, prediction + upper quantile of r]

Three points matter:

* **Units are the independent units, cycles are not.** Two cycles of one unit have almost
  the same error, so counting each cycle as one observation would claim far more evidence
  than there is. Every unit gets the same total weight 1 / (G + 1), shared among its
  cycles, and the remaining 1 / (G + 1) stands for the new unit (hierarchical conformal
  prediction, Lee, Barber and Willett, arXiv:2306.06342).
* **The error depends on the prediction.** It is small close to failure and large in mid-life,
  so the quantiles are computed separately for each band of PREDICTED RUL (Mondrian
  conformal prediction). The band is known when predicting; the true RUL is not.
* **Each tail has its own quantile** (alpha / 2 each), because a late prediction and an early
  one do not have the same cost. The lower limit alone is a bound with level 1 - alpha / 2.

What is guaranteed: approximately the requested coverage ON AVERAGE over units like those of
training. It is not a guarantee for one given unit, nor for a new failure mode. The final
model is refitted on all the units, so the exact finite-sample theorem does not apply and
the coverage must be measured on the test set (scripts/evaluate_intervals.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

N_BANDS = 5  # bands of predicted RUL, equal in width, from 0 to rul_max
FOLDS = 5


def grouped_upper_quantile(scores: np.ndarray, groups: np.ndarray, level: float) -> float:
    """Smallest q such that the unit-weighted share of scores <= q reaches ``level``.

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


def fold_of_unit(unit, folds: int = FOLDS) -> np.ndarray:
    """Cross-validation fold of each row. A unit is never split between folds."""
    unit = np.asarray(unit)
    fold = np.empty(len(unit), int)
    for k, (_, va) in enumerate(GroupKFold(folds).split(unit, groups=unit)):
        fold[va] = k
    return fold


def calibration_rows(unit) -> np.ndarray:
    """Rows used to calibrate: from 1/4 of the life of each unit to its failure, the same range
    in which the thesis cuts the validation units to imitate the test set. The rows of each
    unit must be in the order of its cycles."""
    unit = pd.Series(np.asarray(unit))
    g = unit.groupby(unit)
    return (g.cumcount() >= g.transform("size") // 4).to_numpy()


@dataclass
class IntervalCalibration:
    """Limits of the error r = true - predicted for each band of predicted RUL."""

    alpha: float
    rul_max: float
    edges: np.ndarray  # (B + 1,)
    lower: np.ndarray  # (B,)  usually negative
    upper: np.ndarray  # (B,)  usually positive
    n_units: np.ndarray  # (B,)  units behind each band

    @property
    def level(self) -> float:
        return 1.0 - self.alpha

    @classmethod
    def fit(cls, pred, true, unit, alpha: float, rul_max: float, edges=None) -> IntervalCalibration:
        """``pred`` must be out-of-fold predictions: the model must not have seen the unit."""
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        pred, unit = np.asarray(pred, float), np.asarray(unit)
        edges = np.linspace(0, rul_max, N_BANDS + 1) if edges is None else np.asarray(edges, float)
        r = np.minimum(np.asarray(true, float), rul_max) - pred
        band = cls._band(pred, edges)
        lower, upper, n = [], [], []
        for b in range(len(edges) - 1):
            i = band == b
            upper.append(grouped_upper_quantile(r[i], unit[i], 1 - alpha / 2))
            lower.append(-grouped_upper_quantile(-r[i], unit[i], 1 - alpha / 2))
            n.append(len(np.unique(unit[i])))
        # With too few units the limit is infinite: rul_max is just as uninformative, and finite.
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
            "method": "unit-grouped conformal calibration by band of predicted RUL",
            "alpha": self.alpha,
            "rul_max": self.rul_max,
            "edges": self.edges.tolist(),
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "n_units": self.n_units.tolist(),
        }
        Path(path).write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> IntervalCalibration:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        arrays = (np.asarray(d[k], float) for k in ("edges", "lower", "upper"))
        return cls(d["alpha"], d["rul_max"], *arrays, np.asarray(d["n_units"], int))
