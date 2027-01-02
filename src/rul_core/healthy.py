"""Healthy-state calibration frozen as arrays, so it can be applied to ONE new unit.

There are two, with the same ``sensors`` and ``transform``. The SystemSpec decides which one:
``RegimeCalibration`` when the operating conditions take a few discrete values, and
``ContinuousCalibration`` when they change all the time.

RegimeCalibration
-----------------
``energy_rul.data.preprocess`` computes the same transformation, but only for the files of the
thesis and without returning the whitening matrices. This module does exactly the same steps
(Sec. 3.3.1-3.3.2 of the thesis) for any conditions and sensors, and stores the result:

  regime   : the operating conditions rounded to the decimals given by the SystemSpec;
  z        : (s - mean_healthy[regime]) / std_healthy[regime];
  v        : z @ R^{-1/2}  (ZCA-cor whitening with the healthy correlation matrix of the regime).

ContinuousCalibration
---------------------
A polynomial learns what each sensor should read in a healthy unit, given the conditions of that
moment: s_healthy(c). A cycle (a flight) may have many readings, so it is summarised afterwards:

  e        : mean over the readings of the cycle of s - s_healthy(c);
  z        : e / (std of e in healthy cycles);
  v        : z @ R^{-1/2}, as above.

The mean has to come after the subtraction: the mean of a sensor over a flight is not its value
at the mean conditions of the flight.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

from .spec import SystemSpec

EPS_EIGENVALUE = 1e-6  # relative floor for the eigenvalues in the whitening (thesis value)
DEGREES = (1, 2, 3, 4)  # candidates for the polynomial of ContinuousCalibration
MAX_FOLDS = 10  # for the cross-validation by units
MARGIN = 0.1  # how far outside the conditions of the healthy data it may go (share of their range)


class UnknownRegimeError(ValueError):
    """The operating conditions do not match what was seen in training."""


def whitening_matrix(R: np.ndarray, eps_eigenvalue: float = EPS_EIGENVALUE) -> np.ndarray:
    """R^{-1/2}"""
    ev, U = np.linalg.eigh(R)
    ev_c = np.maximum(ev, eps_eigenvalue * ev.max())
    return U @ np.diag(ev_c**-0.5) @ U.T


def regime_keys(df: pd.DataFrame, conditions: dict[str, int]) -> np.ndarray:
    if not conditions:  # a system that always works at the same point
        return np.empty((len(df), 0))
    return np.column_stack([df[c].round(d).to_numpy(float) for c, d in conditions.items()])


@dataclass
class RegimeCalibration:
    conditions: dict[str, int]  # name -> decimals
    sensors: list[str]
    regimes: np.ndarray  # (R, C) rounded operating conditions, sorted
    mean: np.ndarray  # (R, D)
    std: np.ndarray  # (R, D)
    whitening: np.ndarray  # (R, D, D)  R^{-1/2}

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(
        cls,
        train: pd.DataFrame,
        conditions: dict[str, int],
        sensors: list[str],
        healthy_cycles: int,
        eps_eigenvalue: float = EPS_EIGENVALUE,
    ) -> RegimeCalibration:
        """Same statistics as ``energy_rul.data.preprocess`` (first ``healthy_cycles`` of every
        training unit, per regime).

        The arrays are kept in column order, as pandas gives them to ``energy_rul``: the order of
        the sums changes the last decimals (1e-11), and the training of the GB-RBM amplifies that
        until it ends in a different optimum. This way it reproduces the thesis bit by bit."""
        keys = regime_keys(train, conditions)
        regimes = np.array(sorted({tuple(k) for k in keys}))
        codes = cls._codes(keys, regimes, conditions)
        healthy = (train["cycle"] <= healthy_cycles).to_numpy()
        X = train[sensors].to_numpy(float)
        D = len(sensors)
        mean, std = np.zeros((len(regimes), D)), np.zeros((len(regimes), D))
        whitening = np.zeros((len(regimes), D, D))
        for r in range(len(regimes)):
            ref = np.asfortranarray(X[healthy & (codes == r)])
            mu = ref.mean(0)
            sd = ref.std(0, ddof=1)
            sd = np.where(sd > 0, sd, 1.0)
            mean[r], std[r] = mu, sd
            whitening[r] = whitening_matrix(np.cov((ref - mu) / sd, rowvar=False), eps_eigenvalue)
        return cls(dict(conditions), list(sensors), regimes, mean, std, whitening)

    # ------------------------------------------------------------------ applying
    @staticmethod
    def _codes(keys: np.ndarray, regimes: np.ndarray, names) -> np.ndarray:
        match = np.all(np.isclose(keys[:, None, :], regimes[None, :, :], rtol=0, atol=1e-9), axis=2)
        found = match.any(axis=1)
        if not found.all():
            bad = keys[~found][0].tolist()
            raise UnknownRegimeError(
                f"Operating conditions {bad} (rounded {', '.join(names)}) do not match any regime seen in "
                f"training: {regimes.tolist()}"
            )
        return match.argmax(axis=1)

    def regime(self, df: pd.DataFrame) -> np.ndarray:
        return self._codes(regime_keys(df, self.conditions), self.regimes, self.conditions)

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (regime codes, z, v) for every row of ``df``."""
        codes = self.regime(df)
        X = df[self.sensors].to_numpy(float)
        z, v = np.empty_like(X), np.empty_like(X)
        for r in np.unique(codes):  # same operations, in the same order, as preprocess
            i = codes == r
            zi = (np.asfortranarray(X[i]) - self.mean[r]) / self.std[r]
            z[i], v[i] = zi, zi @ self.whitening[r]
        return codes, z, v

    # ------------------------------------------------------------------ I/O
    def save(self, path: Path) -> None:
        np.savez(
            path,
            sensors=np.array(self.sensors),
            regimes=self.regimes,
            mean=self.mean,
            std=self.std,
            whitening=self.whitening,
        )

    @classmethod
    def load(cls, path: Path, conditions: dict[str, int]) -> RegimeCalibration:
        P = np.load(path)
        return cls(dict(conditions), [str(s) for s in P["sensors"]], P["regimes"], P["mean"], P["std"], P["whitening"])


@dataclass
class ContinuousCalibration:
    conditions: list[str]
    sensors: list[str]
    low: np.ndarray  # (C,) range of the conditions in the healthy data
    high: np.ndarray  # (C,)
    degree: int
    coef: np.ndarray  # (terms, D) healthy value of each sensor, as a polynomial of the conditions
    std: np.ndarray  # (D,) of the healthy cycles, in the units of the sensor
    whitening: np.ndarray  # (D, D)  R^{-1/2}
    cv_error: np.ndarray  # one per candidate degree: error on units left out, relative to the sensor

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(
        cls, train: pd.DataFrame, conditions: list[str], sensors: list[str], healthy_cycles: int, degrees=DEGREES
    ) -> ContinuousCalibration:
        """Uses the first ``healthy_cycles`` of every training unit.

        The degree, the std and the correlations come from units that the polynomial has not seen.
        With its own units they would look better than they are in a new one."""
        conditions, sensors = list(conditions), list(sensors)
        healthy = train[train["cycle"] <= healthy_cycles]
        c, X = healthy[conditions].to_numpy(float), healthy[sensors].to_numpy(float)
        units, unit = np.unique(healthy["unit"].to_numpy(), return_inverse=True)
        if len(units) < 3:
            raise ValueError(f"At least 3 training units are needed, got {len(units)}")
        low, high, scale = c.min(0), c.max(0), np.where(X.std(0) > 0, X.std(0), 1.0)

        fold, left_out, error = unit % min(len(units), MAX_FOLDS), {}, []
        for degree in degrees:
            P, e = _polynomial(c, low, high, degree), np.empty_like(X)
            for k in np.unique(fold):
                e[fold == k] = X[fold == k] - P[fold == k] @ _least_squares(P[fold != k], X[fold != k])
            left_out[degree] = e
            error.append([np.sqrt(((e[unit == u] / scale) ** 2).mean()) for u in range(len(units))])
        error = np.array(error)  # (degrees, units)
        # One-standard-error rule, as in the thesis: the simplest one that is as good as the best.
        best = error.mean(1).argmin()
        limit = error[best].mean() + error[best].std(ddof=1) / np.sqrt(len(units))
        degree = degrees[int(np.argmax(error.mean(1) <= limit))]

        e = _mean_per_cycle(healthy, left_out[degree])
        std = np.sqrt((e**2).mean(0))
        std = np.where(std > 0, std, 1.0)
        whitening = whitening_matrix((e / std).T @ (e / std) / len(e))
        coef = _least_squares(_polynomial(c, low, high, degree), X)
        return cls(conditions, sensors, low, high, degree, coef, std, whitening, error.mean(1))

    # ------------------------------------------------------------------ applying
    def expected(self, df: pd.DataFrame) -> np.ndarray:
        """What a healthy unit would read in each row of ``df``."""
        c, margin = df[self.conditions].to_numpy(float), MARGIN * (self.high - self.low)
        outside = (c < self.low - margin) | (c > self.high + margin)
        if outside.any():
            row, j = np.argwhere(outside)[0]
            raise UnknownRegimeError(
                f"{self.conditions[j]} = {c[row, j]:g} is outside the range seen in training, "
                f"{self.low[j]:g} to {self.high[j]:g}: a polynomial cannot be trusted there"
            )
        return _polynomial(c, self.low, self.high, self.degree) @ self.coef

    def residual(self, df: pd.DataFrame) -> np.ndarray:
        """Mean difference with a healthy unit, in the units of the sensors. One row per cycle."""
        return _mean_per_cycle(df, df[self.sensors].to_numpy(float) - self.expected(df))

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (regime codes, z, v) for every CYCLE of ``df``, which is sorted by unit and cycle."""
        z = self.residual(df) / self.std
        return np.zeros(len(z), int), z, z @ self.whitening

    # ------------------------------------------------------------------ I/O
    def save(self, path: Path) -> None:
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path: Path) -> ContinuousCalibration:
        P = np.load(path)
        names = {k: [str(s) for s in P[k]] for k in ("conditions", "sensors")}
        arrays = {k: P[k] for k in ("low", "high", "coef", "std", "whitening", "cv_error")}
        return cls(**names, **arrays, degree=int(P["degree"]))


def _polynomial(c: np.ndarray, low: np.ndarray, high: np.ndarray, degree: int) -> np.ndarray:
    """All the products of up to ``degree`` conditions, first rescaled to [-1, 1]."""
    x = 2 * (c - low) / np.where(high > low, high - low, 1.0) - 1
    terms = [np.ones(len(x))]
    for d in range(1, degree + 1):
        terms += [x[:, list(i)].prod(1) for i in combinations_with_replacement(range(x.shape[1]), d)]
    return np.column_stack(terms)


def _least_squares(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(P, X, rcond=1e-10)[0]


def _mean_per_cycle(df: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    keys = [df["unit"].to_numpy(), df["cycle"].to_numpy()]
    return pd.DataFrame(values).groupby(keys, sort=False).mean().to_numpy()


# ---------------------------------------------------------------------- which one
def fit_healthy(train: pd.DataFrame, spec: SystemSpec) -> RegimeCalibration | ContinuousCalibration:
    if spec.continuous:
        return ContinuousCalibration.fit(train, list(spec.conditions), spec.sensors, spec.healthy_cycles)
    return RegimeCalibration.fit(train, spec.conditions, spec.sensors, spec.healthy_cycles)


def load_healthy(path: Path, spec: SystemSpec) -> RegimeCalibration | ContinuousCalibration:
    return ContinuousCalibration.load(path) if spec.continuous else RegimeCalibration.load(path, spec.conditions)
