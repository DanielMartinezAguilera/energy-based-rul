"""The production model reproduces the thesis results (needs the NASA data)."""

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, needs_data

from energy_rul.config import CFG
from energy_rul.data import columns_v, preprocess, read_subset
from energy_rul.physics import columns_for
from energy_rul.pipeline import physics_channel
from energy_rul.regression import metrics_, target
from rul_service.intervals import calibrate_intervals

pytestmark = needs_data


@pytest.fixture(scope="module")
def fd001():
    return read_subset("FD001")


def test_calibration_reproduces_preprocess(bundle, fd001):
    _, df_te, S, _, _ = preprocess("FD001", CFG["HEALTHY_CYCLES"])
    te = fd001[1].sort_values(["engine", "cycle"]).reset_index(drop=True)
    _, _, v = bundle.calibration.transform(te)
    assert S == bundle.sensors
    np.testing.assert_allclose(v, df_te[columns_v(S)].to_numpy(), rtol=0, atol=1e-9)


def test_test_set_rmse_matches_thesis(predictor, bundle, fd001):
    """Served one engine at a time, the 100 FD001 test engines give the thesis RMSE (seed 0)."""
    test = fd001[1]
    true, pred = [], []
    for _, engine in test.groupby("engine"):
        pred.append(predictor.predict(engine).rul)
        true.append(engine["RUL"].iloc[-1])
    rmse = metrics_(target(true), pred)["RMSE"]
    ref = pd.read_csv(ROOT / "reference_results" / "metrics_all_seeds.csv")
    ref_rmse = ref.query("dataset == 'FD001' and seed == 0 and config == 'hybrid'")["RMSE"].iloc[0]
    assert rmse == pytest.approx(ref_rmse, abs=1e-6)
    assert rmse == pytest.approx(bundle.metadata["test_metrics"]["capped"]["RMSE"], abs=1e-9)


def test_interval_limits_are_reproduced_from_train(bundle):
    """The saved limits come from the training engines alone, with the settings in metadata.json."""
    df_tr, df_te, S, _, _ = preprocess("FD001", CFG["HEALTHY_CYCLES"])
    c = physics_channel(bundle.rbm, df_tr, df_te, S)
    params = {k: bundle.metadata["regressor"][k] for k in ("learning_rate", "min_samples_leaf")}
    again = calibrate_intervals(c["feat_tr"], columns_for(c["groups"], "hybrid"), params, bundle.metadata["seed"], 0.1)
    np.testing.assert_allclose(again.lower, bundle.intervals.lower, atol=1e-6)
    np.testing.assert_allclose(again.upper, bundle.intervals.upper, atol=1e-6)


def test_served_coverage_matches_the_published_table(predictor, fd001):
    """The API covers the same FD001 test engines as reference_results/intervals_test.csv."""
    covered = 0
    for _, engine in fd001[1].groupby("engine"):
        r = predictor.predict(engine)
        covered += r.rul_low <= min(engine["RUL"].iloc[-1], 125) <= r.rul_high
    table = pd.read_csv(ROOT / "reference_results" / "intervals_test.csv")
    row = table.query("dataset == 'FD001' and model == 'hybrid' and method == 'by_band'").iloc[0]
    assert covered == row["covered"]
