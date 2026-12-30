"""The core reproduces the thesis results through the C-MAPSS adapter (needs the NASA data)."""

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, needs_data

from energy_rul.config import CFG
from energy_rul.data import columns_v, preprocess
from energy_rul.pipeline import physics_channel, validation_split
from energy_rul.regression import cross_validation, metrics_
from rul_adapters import cmapss
from rul_core.features import compute_features
from rul_core.healthy import RegimeCalibration
from rul_core.training import fit_intervals, out_of_fold, rmse_at_random_cuts, select_sensors, split_units

pytestmark = needs_data


def params(model):
    return {k: model.metadata["regressor"][k] for k in ("learning_rate", "min_samples_leaf")}


@pytest.fixture(scope="module")
def fd001():
    return cmapss.load("FD001")


@pytest.fixture(scope="module")
def served(predictor, fd001):
    """The 100 test engines, served one at a time."""
    rows = [(e, h["rul"].iloc[-1], predictor.predict(h)) for e, h in fd001[1].groupby("unit")]
    return pd.DataFrame([{"engine": e, "true": min(y, 125), "rul": p.rul, **p.as_dict(False)} for e, y, p in rows])


@pytest.mark.parametrize("subset", ["FD001", "FD002"])  # one operating regime and six
def test_healthy_state_is_identical_to_the_thesis(subset):
    """Bit by bit: a difference of 1e-11 is enough for the GB-RBM to end in another optimum."""
    train, _ = cmapss.load(subset)
    spec = cmapss.spec(subset)
    df_tr, _, S, _, _ = preprocess(subset, CFG["HEALTHY_CYCLES"])
    assert select_sensors(train, spec) == S
    _, _, v = RegimeCalibration.fit(train, spec.conditions, S, spec.healthy_cycles).transform(train)
    np.testing.assert_array_equal(v, df_tr[columns_v(S)].to_numpy())
    np.testing.assert_array_equal(split_units(train["unit"], 0), validation_split(df_tr, 0))


def test_features_and_cross_validation_match_the_thesis(model, fd001):
    df_tr, df_te, S, _, _ = preprocess("FD001", CFG["HEALTHY_CYCLES"])
    thesis = physics_channel(model.rbm, df_tr, df_te, S)["feat_tr"]
    feat, cols = compute_features(fd001[0], model.spec, model.healthy, model.rbm)
    assert cols == model.features
    np.testing.assert_allclose(feat[cols], thesis[cols], rtol=0, atol=1e-7)

    y = np.minimum(feat["rul"].to_numpy(), 125)
    pred = out_of_fold(feat[cols], y, feat["unit"], 0, params(model), 125)
    ours = rmse_at_random_cuts(pred, y, feat["unit"], 0)
    assert ours == pytest.approx(cross_validation(thesis, "hybrid", cols, 0, params(model))["RMSE"], abs=1e-6)


def test_test_set_rmse_matches_thesis(served, model):
    rmse = metrics_(served["true"], served["rul"])["RMSE"]
    ref = pd.read_csv(ROOT / "reference_results" / "metrics_all_seeds.csv")
    ref_rmse = ref.query("dataset == 'FD001' and seed == 0 and config == 'hybrid'")["RMSE"].iloc[0]
    assert rmse == pytest.approx(ref_rmse, abs=1e-6)
    assert rmse == pytest.approx(model.metadata["test_metrics"]["capped"]["RMSE"], abs=1e-9)


def test_interval_limits_are_reproduced_from_train(model, fd001):
    """The saved limits come from the training engines alone, with the settings in metadata.json."""
    again = fit_intervals(model, fd001[0], params(model), model.metadata["seed"], 0.1)
    np.testing.assert_allclose(again.lower, model.intervals.lower, atol=1e-6)
    np.testing.assert_allclose(again.upper, model.intervals.upper, atol=1e-6)


def test_served_coverage_matches_the_published_table(served):
    """The API covers the same FD001 test engines as reference_results/intervals_test.csv."""
    covered = served["true"].between(served["rul_low"], served["rul_high"]).sum()
    table = pd.read_csv(ROOT / "reference_results" / "intervals_test.csv")
    assert covered == table.query("dataset == 'FD001' and model == 'hybrid' and method == 'by_band'")["covered"].iloc[0]
