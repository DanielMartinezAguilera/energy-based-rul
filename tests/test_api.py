"""HTTP contract of the API."""

import pytest
from conftest import load_example
from fastapi.testclient import TestClient

from rul_service.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" runs the startup that loads the model
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_loaded"]


def test_model_info(client):
    info = client.get("/model/info").json()
    assert info["dataset"] == "FD001"
    assert info["min_cycles"] == 10
    assert len(info["sensors"]) == 14
    assert info["intervals"]["level"] == pytest.approx(0.9)


def test_predict(client, thesis_predictions):
    body = load_example(31)
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    out = r.json()
    assert out["engine_id"] == "FD001-test-031"
    assert out["rul"] == pytest.approx(thesis_predictions.loc[31, "rul_pred"])
    assert out["rul_low"] <= out["rul"] <= out["rul_high"]
    assert out["interval_level"] == pytest.approx(0.9)
    assert out["alarm"] is True
    assert out["trajectory"] is None
    assert "X-Process-Time-ms" in r.headers


def test_predict_with_trajectory(client):
    body = load_example(1) | {"include_trajectory": True}
    out = client.post("/predict", json=body).json()
    assert len(out["trajectory"]) == 31
    assert all(out["trajectory"][-1][k] == out[k] for k in ("rul", "rul_low", "rul_high"))


def test_unused_sensors_are_optional(client, model):
    body = load_example(3)
    unused = {f"s{i}" for i in range(1, 22)} - set(model.spec.sensors)
    body["cycles"] = [{k: v for k, v in c.items() if k not in unused} for c in body["cycles"]]
    assert client.post("/predict", json=body).status_code == 200


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b["cycles"][:5],  # too short
        lambda b: [{k: v for k, v in c.items() if k != "s2"} for c in b["cycles"]],  # required sensor missing
        lambda b: [c | {"op3": 60.0} for c in b["cycles"]],  # unknown operating regime
        lambda b: [c | {"s2": "abc"} for c in b["cycles"]],  # not a number
        lambda b: [c | {"s2": None} for c in b["cycles"]],  # empty
    ],
)
def test_invalid_history_gives_422(client, mutate):
    body = load_example(3)
    body["cycles"] = mutate(body)
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert r.json()["detail"]


def test_malformed_request_gives_422(client):
    assert client.post("/predict", json={"cycles": [{"cycle": "abc"}]}).status_code == 422
    assert client.post("/predict", json={"cycles": []}).status_code == 422
