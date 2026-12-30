"""Train the thesis model once and save it as a versioned model for the API.

    python scripts/export_model.py                    # FD001, seed 0 -> models/FD001/ (~1 min)
    python scripts/export_model.py --dataset FD003
    python scripts/export_model.py --intervals-only   # recalibrate the intervals of a saved model

The training itself is in rul_core/training.py and the data come through rul_adapters/cmapss.py.
The GB-RBM uses the (M, lambda) selected in the thesis (Table "Chosen models"); pass --select to
rerun the selection, which takes much longer.

Before saving, the model is served one test engine at a time, as the API does, and the RMSE must
match the reference run of the thesis for that seed. Otherwise nothing is written.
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

from energy_rul.data import preprocess  # noqa: E402
from energy_rul.gbrbm import select_model  # noqa: E402
from energy_rul.pipeline import rbm_data  # noqa: E402
from energy_rul.regression import metrics_  # noqa: E402
from rul_adapters import cmapss  # noqa: E402
from rul_core.model import Model, write_metadata  # noqa: E402
from rul_core.predictor import Predictor  # noqa: E402
from rul_core.training import REGRESSOR, fit_intervals, fit_model  # noqa: E402
from rul_service import __version__  # noqa: E402

# (M, lambda) chosen in the thesis by exact validation NLL + one-standard-error rule (seed 0).
THESIS_SELECTION = {"FD001": (8, 1e-2), "FD002": (20, 1e-4), "FD003": (12, 1e-3), "FD004": (20, 1e-4)}
INTERVAL_ALPHA = 0.10  # 90 % intervals
MAX_RMSE_ERROR = 1e-6


def interval_metadata(intervals):
    return {"level": intervals.level, "calibrated_on": "train, out-of-fold predictions grouped by unit"}


def recalibrate(folder):
    """Refit only intervals.json of a saved model. The other files are left as they are."""
    model = Model.load(folder)
    m = model.metadata
    params = {k: m["regressor"][k] for k in ("learning_rate", "min_samples_leaf")}
    intervals = fit_intervals(model, cmapss.load(m["dataset"])[0], params, m["seed"], INTERVAL_ALPHA)
    intervals.save(folder / "intervals.json")
    write_metadata(folder, m | {"service_version": __version__, "intervals": interval_metadata(intervals)})
    print(f"Intervals of {m['model_version']} saved to {folder}")
    print(json.dumps(intervals.summary(), indent=2))


def thesis_selection(ds, seed):
    df_tr, _, S, _, info = preprocess(ds, cmapss.spec(ds).healthy_cycles)
    _, picked = select_model(*rbm_data(df_tr, S, seed))
    return int(picked["M"]), float(picked["l2"])


def reference_rmse(ds, seed):
    ref = pd.read_csv(ROOT / "reference_results" / "metrics_all_seeds.csv")
    ref = ref.query("dataset == @ds and seed == @seed and config == 'hybrid'")["RMSE"]
    return float(ref.iloc[0]) if len(ref) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="FD001", choices=cmapss.SUBSETS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="output folder (default: models/<dataset>)")
    ap.add_argument("--select", action="store_true", help="rerun the (M, lambda) selection of the thesis")
    ap.add_argument("--intervals-only", action="store_true", help="only recalibrate the intervals of a saved model")
    a = ap.parse_args()
    ds, seed = a.dataset, a.seed
    out = a.out or ROOT / "models" / ds
    if a.intervals_only:
        return recalibrate(out)

    train, test = cmapss.load(ds)
    M, l2 = thesis_selection(ds, seed) if a.select else THESIS_SELECTION[ds]
    model, report = fit_model(train, cmapss.spec(ds), M, l2, seed, INTERVAL_ALPHA)

    predictor = Predictor(model)
    rows = [(u, h["rul"].iloc[-1], predictor.predict(h).rul) for u, h in test.groupby("unit")]
    pred = pd.DataFrame(rows, columns=["engine", "rul_true", "rul_pred"])
    capped = metrics_(np.minimum(pred["rul_true"], model.spec.rul_max), pred["rul_pred"])
    ref = reference_rmse(ds, seed)
    print(f"Test, one engine at a time: RMSE {capped['RMSE']:.4f} (thesis, seed {seed}: {ref})")
    if ref is not None and not a.select and abs(capped["RMSE"] - ref) > MAX_RMSE_ERROR:
        sys.exit("The model does not reproduce the thesis: nothing was saved")

    keys = ("iterations", "best_iteration", "nll_val", "nll_train", "s_max", "convexity_bound")
    metadata = {
        "model_version": f"{ds.lower()}-seed{seed}-{dt.date.today():%Y%m%d}-pi90",
        "dataset": ds,
        "seed": seed,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "service_version": __version__,
        "gbrbm": {
            "M": M,
            "l2": l2,
            "selection": "rerun" if a.select else "thesis",
            **{k: report.gbrbm[k] for k in keys},
        },
        "regressor": {
            "type": "HistGradientBoostingRegressor",
            **REGRESSOR,
            **report.params,
            "cv_grid": report.grid,
        },
        "intervals": interval_metadata(model.intervals),
        "test_metrics": {
            "capped": capped,
            "uncapped": metrics_(pred["rul_true"], pred["rul_pred"]),
            "n_engines": len(pred),
            "reference_rmse_thesis": ref,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    model.save(out, metadata)
    pred.to_csv(out / "test_predictions.csv", index=False)
    print(f"Saved model {metadata['model_version']} to {out}")


if __name__ == "__main__":
    main()
