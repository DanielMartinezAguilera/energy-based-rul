"""Healthy state when the operating conditions change all the time, on an invented machine."""

import numpy as np
import pandas as pd
import pytest

from rul_core import training
from rul_core.healthy import ContinuousCalibration, UnknownRegimeError
from rul_core.model import Model
from rul_core.predictor import InvalidHistoryError, Predictor
from rul_core.spec import SystemSpec

TURBINE = SystemSpec(
    name="invented wind turbine",
    conditions={"wind": None, "air": None},
    sensors=["power", "heat", "sound"],
    rul_max=60,
    healthy_cycles=15,
    reference_cycles=5,
    span_ewma=6,
    slope_window=10,
    alarm_persistence=3,
)
CONDITIONS = list(TURBINE.conditions)


def healthy_sensors(wind, air):
    """What a turbine without wear reads: curved, so the mean wind does not give the mean power."""
    return np.column_stack([wind**2 * air, 3 * wind + air**2, wind * air])


def lives(units: int, seed: int, readings: int = 8, noise: float = 0.05) -> pd.DataFrame:
    """Each cycle has several readings at different wind. Wear grows at the end of the life."""
    rng, out = np.random.default_rng(seed), []
    for u in range(units):
        n = int(rng.integers(60, 111))
        t = np.repeat(np.arange(1, n + 1), readings)
        wind, air = rng.uniform(0, 3, len(t)), np.repeat(rng.uniform(1, 2, n), readings)
        wear = np.where(t > 20, ((t - 20) / (n - 20)) ** 2, 0)
        x = healthy_sensors(wind, air) + wear[:, None] * [-0.6, 0.9, 0] + rng.normal(0, noise, (len(t), 3))
        d = pd.DataFrame(x, columns=TURBINE.sensors).assign(unit=u, cycle=t, wind=wind, air=air, rul=n - t, wear=wear)
        out.append(d)
    return pd.concat(out, ignore_index=True)


@pytest.fixture(scope="module")
def healthy():
    return ContinuousCalibration.fit(lives(8, seed=0), CONDITIONS, TURBINE.sensors, TURBINE.healthy_cycles)


def test_learns_the_healthy_sensors_of_a_new_unit(healthy):
    new = lives(1, seed=1)
    truth = healthy_sensors(new["wind"], new["air"])
    np.testing.assert_allclose(healthy.expected(new), truth, atol=0.05)
    assert healthy.degree == 3  # power = wind^2 * air


def test_residual_follows_the_wear_and_not_the_conditions(healthy):
    new = lives(20, seed=2)
    cycles = TURBINE.one_row_per_cycle(new)
    _, z, v = healthy.transform(new)
    assert len(z) == len(v) == len(cycles)
    early = (cycles["cycle"] <= 20).to_numpy()
    wind = new.groupby(["unit", "cycle"])["wind"].mean().to_numpy()
    for j in range(3):
        assert abs(np.corrcoef(z[early, j], wind[early])[0, 1]) < 0.15
    np.testing.assert_allclose(z[early].std(0), 1, atol=0.2)
    np.testing.assert_allclose(np.cov(v[early], rowvar=False), np.eye(3), atol=0.3)
    residual = healthy.residual(new)
    np.testing.assert_allclose(residual[:, 0], -0.6 * cycles["wear"], atol=0.15)
    np.testing.assert_allclose(residual[:, 1], 0.9 * cycles["wear"], atol=0.15)


def test_refuses_conditions_it_has_not_seen(healthy):
    storm = lives(1, seed=3).assign(wind=9.0)
    with pytest.raises(UnknownRegimeError, match="wind = 9 is outside"):
        healthy.transform(storm)


def test_discrete_and_continuous_conditions_do_not_mix():
    with pytest.raises(ValueError, match="cannot be mixed"):
        SystemSpec("mixed", {"wind": None, "mode": 0}, ["power"], 60, 15, 5, 6, 10, 3)


def test_whole_model_is_trained_saved_and_used(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "GRID", [{"learning_rate": 0.1, "min_samples_leaf": 20}])
    monkeypatch.setattr(training, "REGRESSOR", {"max_iter": 60, "max_leaf_nodes": 15})
    model, _ = training.fit_model(lives(30, seed=4), TURBINE, M=2, l2=1e-2)
    model.save(tmp_path, {"model_version": "turbine-1"})
    loaded = Model.load(tmp_path)
    np.testing.assert_array_equal(loaded.healthy.coef, model.healthy.coef)

    predictor, rng, true, pred = Predictor(loaded), np.random.default_rng(5), [], []
    for _, life in lives(30, seed=6).groupby("unit"):
        last = int(rng.integers(life["cycle"].max() // 4, life["cycle"].max())) + 1
        seen = life[life["cycle"] <= last]
        p = predictor.predict(seen)
        assert p.last_cycle == last and len(p.trajectory) == last
        true.append(min(seen["rul"].iloc[-1], 60))
        pred.append(p.rul)
    assert np.sqrt(np.mean((np.array(pred) - true) ** 2)) < 0.6 * np.std(true)

    gap = life[life["cycle"] != 3]
    with pytest.raises(InvalidHistoryError, match="consecutive"):
        predictor.predict(gap)
