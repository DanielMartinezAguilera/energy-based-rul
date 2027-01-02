"""Train a model for any system from its run-to-failure history: the procedure of the thesis.

1. healthy-state calibration and whitening;
2. GB-RBM by exact maximum likelihood, without looking at the RUL;
3. hyperparameters of the regressor by cross-validation grouped by unit;
4. regressor fitted on all the training units;
5. prediction intervals from the out-of-fold errors.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from energy_rul.config import CFG
from energy_rul.gbrbm import train_ml
from energy_rul.regression import metrics_

from .features import compute_features
from .healthy import fit_healthy, regime_keys
from .intervals import IntervalCalibration, calibration_rows, fold_of_unit
from .model import Model
from .spec import SystemSpec

# Training choices of the thesis, the same for every system.
REGRESSOR = CFG["GBR_FIXED"]
GRID = CFG["GBR_GRID"]
MIN_SENSOR_STD = CFG["TOL_STD_SENSOR"]
VAL_FRACTION = CFG["VAL_FRACTION_RBM"]
CUTS_PER_UNIT = CFG["CUTS_PER_ENGINE"]


def select_sensors(train: pd.DataFrame, spec: SystemSpec) -> list[str]:
    """Drop the sensors that do not move inside the operating regimes."""
    discrete = spec.conditions and not spec.continuous
    regime = pd.MultiIndex.from_arrays(regime_keys(train, spec.conditions).T) if discrete else None
    code = regime.factorize()[0] if regime is not None else np.zeros(len(train), int)
    std = train.groupby(code)[spec.sensors].std().mean()
    return [s for s in spec.sensors if std[s] > MIN_SENSOR_STD]


def split_units(unit: pd.Series, seed: int) -> np.ndarray:
    """True for the rows of the units held out to stop the training of the GB-RBM."""
    units = np.sort(unit.unique())
    n = int(round(VAL_FRACTION * len(units)))
    return unit.isin(np.random.default_rng(seed).choice(units, n, replace=False)).to_numpy()


def new_regressor(seed: int, params: dict) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(random_state=seed, **REGRESSOR, **params)


def out_of_fold(X: pd.DataFrame, y: np.ndarray, unit, seed: int, params: dict, rul_max: float) -> np.ndarray:
    """Prediction of every row by a regressor that has not seen its unit."""
    fold, pred = fold_of_unit(unit), np.empty(len(y))
    for k in np.unique(fold):
        pred[fold == k] = new_regressor(seed, params).fit(X[fold != k], y[fold != k]).predict(X[fold == k])
    return np.clip(pred, 0, rul_max)


def rmse_at_random_cuts(pred: np.ndarray, y: np.ndarray, unit: pd.Series, seed: int) -> float:
    """RMSE at a few random cycles per unit, between 1/4 of its life and the end (as in the thesis)."""
    rng, rows, fold = np.random.default_rng(seed), [], fold_of_unit(unit)
    unit = unit.reset_index(drop=True)
    for k in np.unique(fold):
        for _, i in unit[fold == k].groupby(unit[fold == k]).groups.items():
            n = len(i)
            late = np.arange(n // 4, n)
            rows += list(i[rng.choice(late, min(CUTS_PER_UNIT, len(late)), replace=False)])
    return metrics_(y[rows], pred[rows])["RMSE"]


@dataclass
class TrainingReport:
    gbrbm: dict
    params: dict
    grid: list[dict]


def fit_intervals(model: Model, train: pd.DataFrame, params: dict, seed: int, alpha: float) -> IntervalCalibration:
    """Limits of the prediction intervals, from the training units only."""
    train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    feat, cols = compute_features(train, model.spec, model.healthy, model.rbm)
    y = np.minimum(feat["rul"].to_numpy(), model.spec.rul_max)
    pred = out_of_fold(feat[cols], y, feat["unit"], seed, params, model.spec.rul_max)
    i = calibration_rows(feat["unit"])
    return IntervalCalibration.fit(pred[i], y[i], feat["unit"].to_numpy()[i], alpha, model.spec.rul_max)


def fit_model(
    train: pd.DataFrame, spec: SystemSpec, M: int, l2: float, seed: int = 0, alpha: float = 0.10, log=print
) -> tuple[Model, TrainingReport]:
    """``train`` holds complete lives (table format of the package, with ``rul``)."""
    train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    spec = replace(spec, sensors=select_sensors(train, spec))
    healthy = fit_healthy(train, spec)
    how = f"polynomial of degree {healthy.degree}" if spec.continuous else f"{len(healthy.regimes)} regime(s)"
    log(f"Healthy state: {how}, {len(spec.sensors)} sensors")

    _, _, v = healthy.transform(train)
    held_out = split_units(spec.one_row_per_cycle(train)["unit"], seed)
    fit_v, stop_v = (np.asfortranarray(v[i]) for i in (~held_out, held_out))  # see RegimeCalibration.fit
    rbm, _, info = train_ml(fit_v, stop_v, M, l2, seed)
    log(f"GB-RBM: M = {M}, lambda = {l2:g}, validation NLL {info['nll_val']:.4f} ({info['seconds']:.0f} s)")

    feat, cols = compute_features(train, spec, healthy, rbm)
    y = np.minimum(feat["rul"].to_numpy(), spec.rul_max)
    grid = []
    for p in GRID:
        pred = out_of_fold(feat[cols], y, feat["unit"], seed, p, spec.rul_max)
        grid.append({**p, "CV_RMSE": rmse_at_random_cuts(pred, y, feat["unit"], seed)})
        log(f"Regressor {p}: CV RMSE {grid[-1]['CV_RMSE']:.2f}")
    params = {k: v for k, v in min(grid, key=lambda g: g["CV_RMSE"]).items() if k != "CV_RMSE"}

    model = Model(spec, healthy, rbm, new_regressor(seed, params).fit(feat[cols], y), cols)
    model.intervals = fit_intervals(model, train, params, seed, alpha)
    return model, TrainingReport(info, params, grid)
