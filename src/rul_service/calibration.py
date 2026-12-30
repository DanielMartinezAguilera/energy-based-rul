"""Healthy-state calibration frozen as arrays, so it can be applied to ONE new engine.

``energy_rul.data.preprocess`` computes the same transformation, but only for the official
train/test files and without returning the whitening matrices. This module re-implements
exactly the same steps (Sec. 3.3.1-3.3.2 of the thesis) and stores the result:

  regime   : the three operating settings rounded (altitude to 1 kft, Mach to 0.01, TRA to 1);
  z        : (s - mean_healthy[regime]) / std_healthy[regime];
  v        : z @ R^{-1/2}  (ZCA-cor whitening with the healthy correlation matrix of the regime).

The export script checks that ``transform`` reproduces ``preprocess`` on the test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

OP_COLUMNS = ["op1", "op2", "op3"]
ROUNDING = (0, 2, 0)  # decimals used by energy_rul.data.assign_regime


class UnknownRegimeError(ValueError):
    """The operating settings do not match any regime seen in training."""


def regime_keys(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([df[c].round(d).to_numpy(float) for c, d in zip(OP_COLUMNS, ROUNDING, strict=True)])


@dataclass
class Calibration:
    sensors: list[str]
    regimes: np.ndarray  # (R, 3) rounded operating settings, in the order of energy_rul
    mean: np.ndarray  # (R, D)
    std: np.ndarray  # (R, D)
    whitening: np.ndarray  # (R, D, D)  R^{-1/2}

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, train: pd.DataFrame, sensors: list[str], healthy_cycles: int, eps_eigenvalue: float) -> Calibration:
        """Same statistics as ``energy_rul.data.preprocess`` (first ``healthy_cycles`` of every
        training engine, per regime)."""
        keys = regime_keys(train)
        regimes = np.array(sorted({tuple(k) for k in keys}))
        codes = cls._codes(keys, regimes)
        healthy = (train["cycle"] <= healthy_cycles).to_numpy()
        X = train[sensors].to_numpy(float)
        D = len(sensors)
        mean, std = np.zeros((len(regimes), D)), np.zeros((len(regimes), D))
        whitening = np.zeros((len(regimes), D, D))
        for r in range(len(regimes)):
            ref = X[healthy & (codes == r)]
            mu = ref.mean(0)
            sd = ref.std(0, ddof=1)
            sd = np.where(sd > 0, sd, 1.0)
            R = np.cov((ref - mu) / sd, rowvar=False)
            ev, U = np.linalg.eigh(R)
            ev_c = np.maximum(ev, eps_eigenvalue * ev.max())
            mean[r], std[r] = mu, sd
            whitening[r] = U @ np.diag(ev_c**-0.5) @ U.T
        return cls(list(sensors), regimes, mean, std, whitening)

    # ------------------------------------------------------------------ applying
    @staticmethod
    def _codes(keys: np.ndarray, regimes: np.ndarray) -> np.ndarray:
        match = np.all(np.isclose(keys[:, None, :], regimes[None, :, :], rtol=0, atol=1e-9), axis=2)
        found = match.any(axis=1)
        if not found.all():
            bad = keys[~found][0].tolist()
            raise UnknownRegimeError(
                f"Operating settings {bad} (rounded op1, op2, op3) do not match any regime seen in "
                f"training: {regimes.tolist()}"
            )
        return match.argmax(axis=1)

    def regime(self, df: pd.DataFrame) -> np.ndarray:
        return self._codes(regime_keys(df), self.regimes)

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (regime codes, z, v) for every row of ``df``."""
        codes = self.regime(df)
        X = df[self.sensors].to_numpy(float)
        z, v = np.empty_like(X), np.empty_like(X)
        for r in np.unique(codes):  # same operations, in the same order, as preprocess
            i = codes == r
            z[i] = (X[i] - self.mean[r]) / self.std[r]
            v[i] = z[i] @ self.whitening[r]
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
    def load(cls, path: Path) -> Calibration:
        P = np.load(path)
        return cls([str(s) for s in P["sensors"]], P["regimes"], P["mean"], P["std"], P["whitening"])
