"""The production model reproduces the thesis results (needs the NASA data)."""

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, needs_data

from energy_rul.config import CFG
from energy_rul.data import columns_v, preprocess, read_subset
from energy_rul.regression import metrics_, target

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
