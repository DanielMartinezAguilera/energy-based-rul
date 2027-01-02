"""Prediction intervals: the statistics on simulated engines and the served limits."""

import numpy as np
import pandas as pd
import pytest
from conftest import example_history

from rul_core.intervals import IntervalCalibration, calibration_rows, fold_of_unit, grouped_upper_quantile


def test_one_cycle_per_engine_is_standard_conformal():
    """With one score per engine it is the usual rule: the ceil((n + 1) * level)-th score."""
    scores = np.random.default_rng(0).permutation(np.arange(1, 20))  # n = 19
    assert grouped_upper_quantile(scores, np.arange(19), 0.90) == 18
    assert grouped_upper_quantile(scores, np.arange(19), 0.95) == 19


def test_too_few_engines_give_no_finite_limit():
    assert grouped_upper_quantile(np.arange(10), np.arange(10), 0.95) == np.inf
    assert grouped_upper_quantile(np.array([]), np.array([]), 0.95) == np.inf


def test_every_engine_weighs_the_same():
    """Repeating the cycles of one engine does not change the limit: they are not new evidence."""
    rng = np.random.default_rng(1)
    s, g = rng.normal(size=60), np.repeat(np.arange(30), 2)
    first = g == 0
    s_long, g_long = np.concatenate([s, np.tile(s[first], 500)]), np.concatenate([g, np.zeros(1000, int)])
    assert grouped_upper_quantile(s_long, g_long, 0.9) == grouped_upper_quantile(s, g, 0.9)


def test_coverage_on_simulated_engines():
    """Errors shared by all the cycles of an engine: new engines are still covered >= 90 %."""
    rng = np.random.default_rng(2)
    covered = []
    for _ in range(300):
        G, n = 60, 20
        pred = rng.uniform(40, 90, (G + 1, n))
        true = pred + rng.normal(0, 8, (G + 1, 1)) + rng.normal(0, 3, (G + 1, n))
        engine = np.repeat(np.arange(G), n)
        c = IntervalCalibration.fit(pred[:G].ravel(), true[:G].ravel(), engine, 0.1, 125, edges=(0, 125))
        low, high = c.predict(pred[G])
        covered.append(np.mean((low <= true[G]) & (true[G] <= high)))
    assert 0.90 <= np.mean(covered) <= 0.97


def test_limits_stay_in_range_and_contain_the_prediction():
    c = IntervalCalibration(0.1, 125, np.array([0, 50, 125.0]), np.array([-10, 5.0]), np.array([10, 30.0]), np.ones(2))
    pred = np.array([0, 3, 49.9, 50, 100, 125.0])
    low, high = c.predict(pred)
    assert np.all((0 <= low) & (low <= pred) & (pred <= high) & (high <= 125))
    np.testing.assert_allclose(high[:4], [10, 13, 59.9, 80])  # 50 belongs to the second band


def test_folds_and_calibration_rows_work_by_engine():
    feat = pd.DataFrame({"engine": np.repeat(np.arange(10), 40), "cycle": np.tile(np.arange(1, 41), 10)})
    fold = pd.Series(fold_of_unit(feat["engine"]))
    assert fold.groupby(feat["engine"]).nunique().eq(1).all()
    assert fold.nunique() == 5
    assert feat[calibration_rows(feat["engine"])].groupby("engine")["cycle"].min().eq(11).all()


def test_save_and_load(model, tmp_path):
    model.intervals.save(tmp_path / "i.json")
    again = IntervalCalibration.load(tmp_path / "i.json")
    x = np.linspace(0, 125, 50)
    np.testing.assert_array_equal(again.predict(x), model.intervals.predict(x))


@pytest.mark.parametrize("engine", [1, 3, 31])
def test_served_interval_contains_the_prediction(predictor, engine):
    r = predictor.predict(example_history(engine))
    t = r.trajectory
    assert r.interval_level == pytest.approx(0.9)
    assert (r.rul_low, r.rul_high) == (t["rul_low"].iloc[-1], t["rul_high"].iloc[-1])
    assert ((0 <= t["rul_low"]) & (t["rul_low"] <= t["rul"])).all()
    assert ((t["rul"] <= t["rul_high"]) & (t["rul_high"] <= 125)).all()


def test_interval_is_narrower_close_to_failure(predictor):
    degraded, healthy = predictor.predict(example_history(31)), predictor.predict(example_history(1))
    assert degraded.rul_high - degraded.rul_low < healthy.rul_high - healthy.rul_low
