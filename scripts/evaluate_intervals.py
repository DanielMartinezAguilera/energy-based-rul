"""Measure the RUL prediction intervals on the four C-MAPSS subsets.

    python scripts/evaluate_intervals.py                     # all subsets -> reference_results/intervals_*.csv
    python scripts/evaluate_intervals.py --datasets FD001 --out /tmp/check     # only one, ~1 min

Three ways to build a 90 % interval around the same point model are compared:
  constant  : one pair of error quantiles for every prediction;
  by_band   : one pair per band of predicted RUL (rul_service.intervals, the one served);
  cqr       : two extra gradient-boosting models for the 5 % and 95 % quantiles, then calibrated
              (conformalized quantile regression, Romano, Patterson and Candes, 2019).
Both the hybrid model and the harmonic control (M = 0) of the thesis are evaluated.

The method is CHOSEN ON TRAIN: the limits are calibrated on four folds of engines and scored on
the fifth. The rule was fixed before looking at the test set: smallest mean interval score,
relative to `constant`, over the four subsets with the hybrid model. The official test set is
only used to report the coverage of every method, chosen or not.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from export_model import THESIS_SELECTION  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from energy_rul.config import BLUE, CFG, GREY, RED  # noqa: E402
from energy_rul.data import preprocess  # noqa: E402
from energy_rul.physics import columns_for  # noqa: E402
from energy_rul.pipeline import final_model, physics_channel  # noqa: E402
from energy_rul.regression import cross_validation, new_regressor, target  # noqa: E402
from rul_service.intervals import BANDS, IntervalCalibration, calibration_rows, fold_of_engine  # noqa: E402

ALPHA = 0.10
SEED = 0
CAP = CFG["RUL_MAX"]
MODELS = {"hybrid": "hybrid", "control_harmonic": "harmonic control"}
METHODS = ("constant", "by_band", "cqr")
EDGES = {"constant": (0.0, CAP), "by_band": BANDS, "cqr": (0.0, CAP)}
TRUE_BANDS = [0, 25, 50, 75, 100, 125, np.inf]


def quantile_model(q, params):
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q, random_state=SEED, **CFG["GBR_FIXED"], **(params or {})
    )


def fit_models(X, y, params):
    """The point model and the two quantile models, trained on the same rows."""
    return {
        "point": new_regressor("hybrid", SEED, params).fit(X, y),
        "low": quantile_model(ALPHA / 2, params).fit(X, y),
        "high": quantile_model(1 - ALPHA / 2, params).fit(X, y),
    }


def predict_models(models, X):
    return pd.DataFrame({k: np.clip(m.predict(X), 0, CAP) for k, m in models.items()}, index=X.index)


def fit_limits(method, p, y, engine):
    """Calibrated correction(s) of a method from out-of-fold predictions."""
    if method != "cqr":
        return IntervalCalibration.fit(p["point"], y, engine, ALPHA, CAP, EDGES[method])
    # CQR: the lower and upper models are corrected separately (alpha / 2 in each tail).
    return [IntervalCalibration.fit(p[k], y, engine, ALPHA, CAP, EDGES[method]) for k in ("low", "high")]


def apply_limits(method, limits, p):
    point = p["point"].to_numpy()
    if method != "cqr":
        return limits.predict(point)
    low = np.clip(p["low"].to_numpy() + limits[0].lower[0], 0, CAP)
    high = np.clip(p["high"].to_numpy() + limits[1].upper[0], 0, CAP)
    return np.minimum(low, point), np.maximum(high, point)


def interval_score(y, low, high):
    """Winkler score: width plus 2 / alpha times the distance outside. Smaller is better."""
    return (high - low) + 2 / ALPHA * (np.maximum(low - y, 0) + np.maximum(y - high, 0))


def per_engine_mean(values, engine):
    return float(pd.Series(np.asarray(values, float)).groupby(np.asarray(engine)).mean().mean())


def summarise(y, low, high, engine):
    return {
        "coverage": per_engine_mean((low <= y) & (y <= high), engine),
        "below": per_engine_mean(y < low, engine),
        "above": per_engine_mean(y > high, engine),
        "mean_width": per_engine_mean(high - low, engine),
        "interval_score": per_engine_mean(interval_score(y, low, high), engine),
    }


def evaluate(ds):
    cache = CFG["RESULTS_DIR"] / ds / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    df_tr, df_te, S, _, _ = preprocess(ds, CFG["HEALTHY_CYCLES"])
    M, l2 = THESIS_SELECTION[ds]
    rbm, _, _ = final_model(ds, df_tr, S, CFG["HEALTHY_CYCLES"], M, l2, SEED, cache)
    c = physics_channel(rbm, df_tr, df_te, S)
    tr, te = c["feat_tr"], c["feat_te"]
    last = te.loc[te.groupby("engine")["cycle"].idxmax()]
    y_tr, y_te = target(tr["RUL"]), target(last["RUL"])
    fold = fold_of_engine(tr["engine"])
    used = calibration_rows(tr)

    train_rows, test_rows, cases = [], [], []
    for config, name in MODELS.items():
        cols = columns_for(c["groups"], config)
        params = min(CFG["GBR_GRID"], key=lambda p: cross_validation(tr, config, cols, SEED, p)["RMSE"])
        oof = pd.concat(
            predict_models(fit_models(tr.loc[fold != k, cols], y_tr[fold != k], params), tr.loc[fold == k, cols])
            for k in np.unique(fold)
        ).loc[tr.index]
        final = predict_models(fit_models(tr[cols], y_tr, params), last[cols])
        rmse = float(np.sqrt(np.mean((final["point"] - y_te) ** 2)))
        p, y, engine, f = oof[used], y_tr[used], tr.loc[used, "engine"].to_numpy(), fold[used]
        for method in METHODS:
            key = {"dataset": ds, "model": name, "method": method}
            low, high = np.empty(len(y)), np.empty(len(y))
            for k in np.unique(f):
                limits = fit_limits(method, p[f != k], y[f != k], engine[f != k])
                low[f == k], high[f == k] = apply_limits(method, limits, p[f == k])
            train_rows.append(key | {"engines": len(np.unique(engine))} | summarise(y, low, high, engine))

            low, high = apply_limits(method, fit_limits(method, p, y, engine), final)
            n, hits = len(y_te), int(((low <= y_te) & (y_te <= high)).sum())
            ci = binomtest(hits, n).proportion_ci(method="wilson")
            test_rows.append(
                key
                | {"engines": n, "covered": hits}
                | summarise(y_te, low, high, last["engine"])
                | {"coverage_ci95_low": ci.low, "coverage_ci95_high": ci.high, "point_rmse": rmse}
            )
            cases.append(
                pd.DataFrame(
                    key
                    | {
                        "engine": last["engine"].to_numpy(),
                        "rul_true": last["RUL"].to_numpy(),
                        "rul_pred": final["point"].to_numpy(),
                        "rul_low": low,
                        "rul_high": high,
                    }
                )
            )
            print(
                f"  {name:17s} {method:9s} train cov {train_rows[-1]['coverage']:.3f} "
                f"score {train_rows[-1]['interval_score']:6.1f} | test cov {hits}/{n} = {hits / n:.3f} "
                f"width {test_rows[-1]['mean_width']:5.1f}",
                flush=True,
            )
    return train_rows, test_rows, pd.concat(cases)


def by_true_rul(cases):
    """Coverage by band of TRUE RUL: shows where the average hides a weak spot."""
    d = cases.copy()
    y = np.minimum(d["rul_true"], CAP)
    d["covered"] = (d["rul_low"] <= y) & (y <= d["rul_high"])
    d["late"] = y < d["rul_low"]  # the engine fails before the lower limit: the dangerous miss
    d["width"] = d["rul_high"] - d["rul_low"]
    labels = ["0-25", "25-50", "50-75", "75-100", "100-125", ">=125"]
    d["true_rul"] = pd.cut(d["rul_true"], TRUE_BANDS, right=False, labels=labels)
    g = d.groupby(["dataset", "model", "method", "true_rul"], observed=True)
    return g.agg(
        engines=("covered", "size"), covered=("covered", "sum"), late=("late", "sum"), mean_width=("width", "mean")
    ).reset_index()


def figure(cases, test, method, path):
    """Left: the interval of each FD001 test engine. Right: coverage on test, per subset."""
    d = cases.query("dataset == 'FD001' and model == @MODELS['hybrid'] and method == @method")
    d = d.sort_values(["rul_true", "rul_pred"]).reset_index(drop=True)
    y = np.minimum(d["rul_true"], CAP)
    hit = (d["rul_low"] <= y) & (y <= d["rul_high"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), width_ratios=[2.4, 1], layout="constrained")
    ax.vlines(d.index, d["rul_low"], d["rul_high"], color=BLUE, alpha=0.35, lw=2.5, label="90 % interval")
    ax.plot(d.index[hit], y[hit], "o", color=BLUE, ms=3.5, label=f"True RUL, inside ({hit.sum()})")
    ax.plot(d.index[~hit], y[~hit], "X", color=RED, ms=7, label=f"True RUL, outside ({(~hit).sum()})")
    ax.set(xlabel="FD001 test engines, sorted by true RUL", ylabel=f"RUL (cycles, capped at {CAP})", ylim=(-3, CAP + 5))
    ax.set_title("One interval per engine", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False, fontsize=8)

    t = test.query("model == @MODELS['hybrid'] and method == @method").reset_index(drop=True)
    c, lo, hi = 100 * t["coverage"], 100 * t["coverage_ci95_low"], 100 * t["coverage_ci95_high"]
    bx.axhline(100 * (1 - ALPHA), color=GREY, lw=1.2, ls="--")
    bx.errorbar(t.index, c, yerr=[c - lo, hi - c], fmt="o", color=BLUE, ms=7, lw=2, capsize=0)
    for i, v in enumerate(c):
        bx.annotate(f"{v:.0f} %", (i, v), xytext=(8, 0), textcoords="offset points", va="center")
    text = {"textcoords": "offset points", "ha": "center", "va": "top", "color": "#555", "fontsize": 8}
    bx.annotate("requested", (len(t) - 1, 100 * (1 - ALPHA)), xytext=(0, -4), **text)
    bx.set_xticks(t.index, t["dataset"])
    bx.set(
        xlim=(-0.5, len(t) - 0.3), ylim=(80, 100), yticks=range(80, 101, 5), ylabel="Engines inside the interval (%)"
    )
    bx.set_title("Coverage on test (95 % CI)", loc="left")
    bx.grid(axis="x", visible=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", default=CFG["DATASETS"], choices=CFG["DATASETS"])
    ap.add_argument("--out", type=Path, default=ROOT / "reference_results")
    a = ap.parse_args()
    train, test, cases = [], [], []
    for ds in a.datasets:
        print(ds, flush=True)
        r = evaluate(ds)
        train += r[0]
        test += r[1]
        cases.append(r[2])
    train, test, cases = pd.DataFrame(train), pd.DataFrame(test), pd.concat(cases)

    hybrid = train[train["model"] == MODELS["hybrid"]].pivot(index="dataset", columns="method", values="interval_score")
    relative = hybrid.div(hybrid["constant"], axis=0).mean()[list(METHODS)]
    print("\nInterval score relative to `constant` (cross-validated on train, mean over subsets):")
    print(relative.round(3).to_string())
    print(f"-> chosen on train: {relative.idxmin()}")

    a.out.mkdir(parents=True, exist_ok=True)
    tables = {"train_cv": train, "test": test, "test_by_true_rul": by_true_rul(cases)}
    for name, table in tables.items():
        table.round(4).to_csv(a.out / f"intervals_{name}.csv", index=False)
    results = CFG["RESULTS_DIR"]
    results.mkdir(parents=True, exist_ok=True)
    cases.round(4).to_csv(results / "intervals_test_engines.csv", index=False)
    if "FD001" in a.datasets:
        folder = ROOT / "figures" if a.out == ap.get_default("out") else a.out
        figure(cases, test, "by_band", folder / "rul_intervals.png")
    print(f"\nTables saved in {a.out}")


if __name__ == "__main__":
    main()
