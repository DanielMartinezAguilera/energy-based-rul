"""Train the thesis model once and freeze it as a versioned bundle for the API.

    python scripts/export_model.py                 # FD001, seed 0 -> models/FD001/
    python scripts/export_model.py --dataset FD003
    python scripts/export_model.py --intervals-only    # recalibrate the intervals of a saved model

It follows the thesis procedure step by step and uses its code (energy_rul) unchanged:
  1. healthy-state calibration and whitening (preprocess);
  2. GB-RBM trained by exact maximum likelihood with the (M, lambda) selected in the thesis
     (Table "Chosen models"; pass --select to rerun the selection, which takes much longer);
  3. regressor hyperparameters of the hybrid model by grouped cross-validation on train;
  4. hybrid regressor fitted on all of train and evaluated on the official test set.

Then it adds the RUL prediction intervals (not in the thesis, see rul_service/intervals.py),
calibrated by cross-validation on train. They do not change the predicted RUL.

Before saving, two self-checks must pass, otherwise nothing is written:
  * the frozen calibration reproduces the whitened test data of ``preprocess``;
  * predicting each test engine on its own through the serving code (rul_service) gives the
    same RUL as the batch evaluation of the thesis.
"""

import argparse
import datetime as dt
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402

from energy_rul.config import CFG, CONFIGS  # noqa: E402
from energy_rul.data import columns_v, preprocess, read_subset  # noqa: E402
from energy_rul.gbrbm import select_model, train_ml  # noqa: E402
from energy_rul.physics import columns_for  # noqa: E402
from energy_rul.pipeline import physics_channel, rbm_data  # noqa: E402
from energy_rul.regression import cross_validation, fit_and_evaluate  # noqa: E402
from rul_service import __version__  # noqa: E402
from rul_service.bundle import FEATURE_SETTINGS, FILES, ModelBundle, load_rbm, sha256  # noqa: E402
from rul_service.calibration import Calibration  # noqa: E402
from rul_service.intervals import calibrate_intervals  # noqa: E402
from rul_service.predictor import Predictor  # noqa: E402

# (M, lambda) chosen in the thesis by exact validation NLL + one-standard-error rule (seed 0).
THESIS_SELECTION = {"FD001": (8, 1e-2), "FD002": (20, 1e-4), "FD003": (12, 1e-3), "FD004": (20, 1e-4)}
INTERVAL_ALPHA = 0.10  # 90 % intervals
assert CONFIGS[-1] == "hybrid"


def interval_metadata(intervals):
    return {"level": intervals.level, "calibrated_on": "train, out-of-fold predictions grouped by engine"}


def recalibrate(folder):
    """Refit only intervals.json of a saved model. The other files are left as they are."""
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    ds, seed, reg = metadata["dataset"], metadata["seed"], metadata["regressor"]
    df_tr, df_te, S, _, _ = preprocess(ds, CFG["HEALTHY_CYCLES"])
    feat = physics_channel(load_rbm(folder / "gbrbm.npz"), df_tr, df_te, S)["feat_tr"]
    params = {k: reg[k] for k in ("learning_rate", "min_samples_leaf")}
    intervals = calibrate_intervals(feat, reg["features"], params, seed, INTERVAL_ALPHA)
    intervals.save(folder / "intervals.json")
    metadata["model_version"] = metadata["model_version"].removesuffix("-pi90") + "-pi90"
    metadata["service_version"] = __version__
    metadata["intervals"] = interval_metadata(intervals)
    metadata["sha256"] = {f: sha256(folder / f) for f in FILES}
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Intervals of {metadata['model_version']} saved to {folder}")
    print(json.dumps(intervals.summary(), indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="FD001", choices=CFG["DATASETS"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="output folder (default: models/<dataset>)")
    ap.add_argument(
        "--select", action="store_true", help="rerun the (M, lambda) selection instead of using the thesis values"
    )
    ap.add_argument("--intervals-only", action="store_true", help="only recalibrate the intervals of a saved model")
    a = ap.parse_args()
    ds, seed = a.dataset, a.seed
    out = a.out or ROOT / "models" / ds
    if a.intervals_only:
        return recalibrate(out)

    print(f"[1/5] Calibration ({ds})")
    df_tr, df_te, S, _, info = preprocess(ds, CFG["HEALTHY_CYCLES"])
    raw_tr, raw_te = read_subset(ds)
    calibration = Calibration.fit(raw_tr, S, CFG["HEALTHY_CYCLES"], CFG["EPS_EIGENVALUE"])
    te_sorted = raw_te.sort_values(["engine", "cycle"]).reset_index(drop=True)
    _, _, v = calibration.transform(te_sorted)
    err_v = float(np.abs(v - df_te[columns_v(S)].to_numpy()).max())
    print(f"      {info['n_regimes']} regime(s), {len(S)} sensors; max |v - v_thesis| on test = {err_v:.1e}")
    if err_v > 1e-9:
        sys.exit("Calibration does not reproduce energy_rul.data.preprocess: aborting")

    print("[2/5] GB-RBM by exact maximum likelihood")
    X_tr, X_val, eng_val = rbm_data(df_tr, S, seed)
    if a.select:
        _, picked = select_model(X_tr, X_val, eng_val)
        M, l2 = int(picked["M"]), float(picked["l2"])
    else:
        M, l2 = THESIS_SELECTION[ds]
    mod, _, rbm_info = train_ml(X_tr, X_val, M, l2, seed)
    print(
        f"      M = {M}, lambda = {l2:g}: NLL val {rbm_info['nll_val']:.4f}, "
        f"{rbm_info['iterations']} iterations ({rbm_info['seconds']:.0f} s)"
    )

    print("[3/5] Hybrid regressor: hyperparameters by grouped CV on train")
    c = physics_channel(mod, df_tr, df_te, S)
    cols = columns_for(c["groups"], "hybrid")
    grid = []
    for p in CFG["GBR_GRID"]:
        cv = cross_validation(c["feat_tr"], "hybrid", cols, seed, p)
        grid.append({**p, "CV_RMSE": cv["RMSE"]})
        print(f"      {p} -> CV RMSE {cv['RMSE']:.2f}")
    best = min(grid, key=lambda g: g["CV_RMSE"])
    params = {"learning_rate": float(best["learning_rate"]), "min_samples_leaf": int(best["min_samples_leaf"])}

    print("[4/5] Fit on train, evaluate on the official test set")
    r = fit_and_evaluate(c["feat_tr"], c["feat_te"], "hybrid", cols, seed, params)
    print(f"      test RMSE {r['capped']['RMSE']:.4f} | Score {r['capped']['Score']:.1f}")
    ref = pd.read_csv(ROOT / "reference_results" / "metrics_all_seeds.csv")
    ref_rmse = ref.query("dataset == @ds and seed == @seed and config == 'hybrid'")["RMSE"]
    ref_rmse = float(ref_rmse.iloc[0]) if len(ref_rmse) else None
    if ref_rmse is not None:
        print(f"      reference run of the thesis (seed {seed}): {ref_rmse:.4f}")

    print(f"      calibrating {100 * (1 - INTERVAL_ALPHA):.0f} % intervals by cross-validation on train")
    intervals = calibrate_intervals(c["feat_tr"], cols, params, seed, INTERVAL_ALPHA)

    print("[5/5] Self-check: serving code, one engine at a time")
    bundle = ModelBundle(calibration, mod, r["model"], intervals, {"settings": {k: CFG[k] for k in FEATURE_SETTINGS}})
    predictor = Predictor(bundle)
    served = np.array([predictor.predict(e).rul for _, e in raw_te.groupby("engine")])
    err_pred = float(np.abs(served - r["pred"]).max())
    print(f"      max |RUL served - RUL thesis| over {len(served)} engines = {err_pred:.1e} cycles")
    if err_pred > 1e-6:
        sys.exit("Serving code does not reproduce the thesis evaluation: aborting")

    metadata = {
        "model_version": f"{ds.lower()}-seed{seed}-{dt.date.today():%Y%m%d}-pi90",
        "dataset": ds,
        "seed": seed,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "service_version": __version__,
        "sensors": S,
        "n_regimes": int(info["n_regimes"]),
        "gbrbm": {
            "M": M,
            "l2": l2,
            "selection": "rerun" if a.select else "thesis",
            **{
                k: rbm_info[k]
                for k in ("iterations", "best_iteration", "nll_val", "nll_train", "s_max", "convexity_bound")
            },
        },
        "regressor": {
            "type": "HistGradientBoostingRegressor",
            "features": cols,
            **CFG["GBR_FIXED"],
            **params,
            "cv_grid": grid,
        },
        "intervals": interval_metadata(intervals),
        "settings": {k: CFG[k] for k in FEATURE_SETTINGS},
        "test_metrics": {
            "capped": r["capped"],
            "uncapped": r["uncapped"],
            "n_engines": int(len(served)),
            "reference_rmse_thesis": ref_rmse,
        },
        "self_checks": {"max_abs_error_whitening": err_v, "max_abs_error_served_rul": err_pred},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    bundle.save(out, metadata)
    pd.DataFrame({"engine": r["engine"], "rul_true": r["true"], "rul_pred": r["pred"]}).to_csv(
        out / "test_predictions.csv", index=False
    )
    print(f"Saved model {metadata['model_version']} to {out}")
    print(json.dumps(metadata["test_metrics"]["capped"], indent=2))


if __name__ == "__main__":
    main()
