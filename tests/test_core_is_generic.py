"""The core works with a system it has never heard of, without touching its code."""

import re

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT
from fastapi.testclient import TestClient

from rul_core import training
from rul_core.model import Model
from rul_core.predictor import Predictor
from rul_core.spec import SystemSpec
from rul_service import api

PUMP = SystemSpec(
    name="invented pump",
    conditions={"load": 1},
    sensors=["pressure", "flow", "vibration", "colour"],  # colour never changes
    rul_max=60,
    healthy_cycles=15,
    reference_cycles=5,
    span_ewma=6,
    slope_window=10,
    alarm_persistence=3,
)


def pump_lives(units: int, seed: int) -> pd.DataFrame:
    """Lives of 60 to 110 cycles at two loads. Wear grows towards the end and moves three sensors."""
    rng, lives = np.random.default_rng(seed), []
    for u in range(units):
        n = int(rng.integers(60, 111))
        t = np.arange(1, n + 1)
        load, wear = rng.choice([0.5, 1.0], n), 6 * (t / n) ** 3
        noise = rng.normal(size=(n, 3))
        lives.append(
            pd.DataFrame(
                {
                    "unit": u,
                    "cycle": t,
                    "load": load,
                    "pressure": 10 * load - wear + noise[:, 0],
                    "flow": 5 * load - 0.5 * wear + noise[:, 1],
                    "vibration": 2 * load + wear + noise[:, 2],
                    "colour": 7.0,
                    "rul": n - t,
                }
            )
        )
    return pd.concat(lives, ignore_index=True)


@pytest.fixture(scope="module")
def pump_model(tmp_path_factory):
    """Trained with a small regressor, saved and loaded again."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(training, "GRID", [{"learning_rate": 0.1, "min_samples_leaf": 20}])
        mp.setattr(training, "REGRESSOR", {"max_iter": 60, "max_leaf_nodes": 15})
        model, _ = training.fit_model(pump_lives(40, seed=0), PUMP, M=2, l2=1e-2)
    folder = tmp_path_factory.mktemp("pump")
    model.save(folder, {"model_version": "pump-1"})
    return Model.load(folder), folder


def test_trains_and_predicts_another_system(pump_model):
    model, _ = pump_model
    assert model.spec.sensors == ["pressure", "flow", "vibration"]
    assert len(model.healthy.regimes) == 2
    predictor, rng = Predictor(model), np.random.default_rng(1)
    true, pred, inside = [], [], []
    for _, life in pump_lives(60, seed=1).groupby("unit"):
        seen = life.head(int(rng.integers(len(life) // 4, len(life))) + 1)
        p = predictor.predict(seen)
        true.append(min(seen["rul"].iloc[-1], 60))
        pred.append(p.rul)
        inside.append(p.rul_low <= true[-1] <= p.rul_high)
    error = np.sqrt(np.mean((np.array(pred) - true) ** 2))
    assert error < 0.6 * np.std(true)  # much better than always answering the mean
    assert np.mean(inside) >= 0.8


def test_the_api_serves_it_too(pump_model, monkeypatch):
    model, folder = pump_model
    monkeypatch.setattr(api, "MODEL_DIR", folder)
    life = pump_lives(1, seed=2)
    body = {"cycles": life.drop(columns=["unit", "rul"]).to_dict(orient="records")}
    with TestClient(api.app) as client:
        info = client.get("/model/info").json()
        assert (info["system"], info["conditions"], info["rul_max"]) == ("invented pump", ["load"], 60)
        answer = client.post("/predict", json=body)
        assert answer.status_code == 200
        assert answer.json()["rul"] == pytest.approx(Predictor(model).predict(life).rul)


def test_layers_do_not_know_each_other():
    """The core imports neither adapters nor service, and only the adapters name a dataset."""
    names = r"mapss|turbofan|\bop[123]\b"
    imports = r"^\s*(from|import) ({})\b"
    for layer, forbidden in {
        "rul_core": f"{names}|{imports.format('rul_adapters|rul_service')}",
        "rul_service": f"{names}|{imports.format('rul_adapters')}",
        "rul_adapters": imports.format("rul_service"),
    }.items():
        files = list((ROOT / "src" / layer).glob("*.py"))
        assert files
        for f in files:
            assert not re.search(forbidden, f.read_text(encoding="utf-8"), re.IGNORECASE | re.MULTILINE), f
