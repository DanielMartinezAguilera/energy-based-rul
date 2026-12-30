"""Hybrid regression, evaluation and complementary analyses (Sec. 4.1, 4.6, 4.7, 5)."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GroupKFold

from .config import CFG, CONFIGS, log
from .data import columns_z
from .physics import columns_for


# ==============================================================================
# 7. HYBRID REGRESSION AND EVALUATION (Sec. 4.1, 4.6, 4.7, 5)
# ==============================================================================
def nasa_score(y, p):
    """Saxena et al. (2008). d = predicted - true; d > 0 (late prediction) is penalised more."""
    d = np.asarray(p, float) - np.asarray(y, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def metrics_(y, p):
    d = np.asarray(p, float) - np.asarray(y, float)
    return {"RMSE": float(np.sqrt(np.mean(d ** 2))), "MAE": float(np.mean(np.abs(d))),
            "Score": nasa_score(y, p), "bias": float(np.mean(d))}


def new_regressor(config_name, seed, params=None):
    if config_name == "hi_isotonic":
        return IsotonicRegression(increasing=False, out_of_bounds="clip")
    return HistGradientBoostingRegressor(random_state=seed, **CFG["GBR_FIXED"], **(params or {}))


def _X(df, cols):
    return df["HI"].values if cols is None else df[cols]


def target(rul):
    """Piecewise-linear RUL capped at RUL_MAX (standard C-MAPSS convention)."""
    return np.minimum(np.asarray(rul, float), CFG["RUL_MAX"])


def _cuts(feat_va, rng):
    """Validation rows: CUTS_PER_ENGINE random cycles per engine between 1/4 of its life
    and the end, to mimic the truncation of the test set."""
    rows = []
    for _, grp in feat_va.groupby("engine"):
        n = len(grp)
        k = min(CFG["CUTS_PER_ENGINE"], n - n // 4)
        rows += list(grp.index[rng.choice(np.arange(n // 4, n), k, replace=False)])
    return rows


def cross_validation(var, config_name, cols, seed, params=None):
    """GroupKFold by engine: no engine appears in both training and validation."""
    y = target(var["RUL"])
    rng = np.random.default_rng(seed)
    yt, yp = [], []
    for tr, va in GroupKFold(CFG["FOLDS_CV"]).split(var, y, var["engine"]):
        m = new_regressor(config_name, seed, params).fit(_X(var.iloc[tr], cols), y[tr])
        cut_ = var.loc[_cuts(var.iloc[va], rng)]
        yp += list(np.clip(m.predict(_X(cut_, cols)), 0, CFG["RUL_MAX"]))
        yt += list(target(cut_["RUL"]))
    return metrics_(yt, yp)


def fit_and_evaluate(feat_tr, feat_te, config_name, cols, seed, params=None):
    """Fit on all of train and evaluate on the LAST observed cycle of each test engine."""
    m = new_regressor(config_name, seed, params).fit(_X(feat_tr, cols), target(feat_tr["RUL"]))
    last = feat_te.loc[feat_te.groupby("engine")["cycle"].idxmax()]
    pred = np.clip(m.predict(_X(last, cols)), 0, CFG["RUL_MAX"])
    return {"model": m, "engine": last["engine"].values, "true": last["RUL"].values, "pred": pred,
            "sequence": np.clip(m.predict(_X(feat_te, cols)), 0, CFG["RUL_MAX"]),
            "capped": metrics_(target(last["RUL"]), pred),
            "uncapped": metrics_(last["RUL"].values, pred)}


def select_hyperparameters(feat_tr, groups, seed):
    """Regressor hyperparameters chosen by grouped CV on train (never on test),
    independently and with the same grid for every configuration."""
    rows, chosen_list = [], {}
    for config_name in CONFIGS[1:]:
        cols = columns_for(groups, config_name)
        for p in CFG["GBR_GRID"]:
            cv = cross_validation(feat_tr, config_name, cols, seed, p)
            rows.append({"config": config_name, **p, "CV_RMSE": cv["RMSE"], "CV_Score": cv["Score"]})
        t = pd.DataFrame([f for f in rows if f["config"] == config_name])
        best = t.loc[t["CV_RMSE"].idxmin()]
        chosen_list[config_name] = {k: (int(best[k]) if k == "min_samples_leaf" else float(best[k]))
                                    for k in CFG["GBR_GRID"][0]}
        log(f"    {config_name:17s} -> {chosen_list[config_name]}  (CV RMSE {best['CV_RMSE']:.2f})")
    return chosen_list, pd.DataFrame(rows)


# ==============================================================================
# 8. COMPLEMENTARY ANALYSES
# ==============================================================================
def permutation_importance_cv(var, groups, params, seed):
    """Permutation importance of the hybrid model, computed in CROSS-VALIDATION grouped by
    engine (train only): increase of the RMSE when each block of features is permuted in the
    validation cuts. The test set is not used."""
    rng = np.random.default_rng(seed)
    cols = columns_for(groups, "hybrid")
    y = target(var["RUL"])
    blocks = {"cycle": ["cycle"], f"{len(groups['sensors_delta'])} sensors − engine ref.": groups["sensors_delta"]}
    blocks.update({c: [c] for c in groups["rbm"]})
    increases = {b: [] for b in blocks}
    for tr, va in GroupKFold(CFG["FOLDS_CV"]).split(var, y, var["engine"]):
        mdl = new_regressor("hybrid", seed, params).fit(var.iloc[tr][cols], y[tr])
        cut_ = var.loc[_cuts(var.iloc[va], rng)]
        Xc, yc = cut_[cols].copy(), target(cut_["RUL"])
        base = metrics_(yc, np.clip(mdl.predict(Xc), 0, CFG["RUL_MAX"]))["RMSE"]
        for b, cs in blocks.items():
            for _ in range(CFG["PERMUTATION_REPEATS"]):
                Xp = Xc.copy()
                Xp[cs] = Xp[cs].values[rng.permutation(len(Xp))]
                increases[b].append(metrics_(yc, np.clip(mdl.predict(Xp), 0, CFG["RUL_MAX"]))["RMSE"] - base)
    return (pd.DataFrame([{"block": b, "RMSE_increase_mean": float(np.mean(v)), "RMSE_increase_std": float(np.std(v))}
                          for b, v in increases.items()])
            .sort_values("RMSE_increase_mean", ascending=False).reset_index(drop=True))


def holm(p):
    """Holm-Bonferroni correction for multiple comparisons."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    fitted = np.empty_like(p)
    cum = 0.0
    for r, i in enumerate(order):
        cum = max(cum, min(1.0, (len(p) - r) * p[i]))
        fitted[i] = cum
    return fitted


def statistical_comparison(mean_preds, true_):
    """Compare the hybrid with each alternative on the same test engines (mean prediction
    across seeds): Wilcoxon signed-rank test on |error| (with Holm correction) and bootstrap
    95 % CI of the RMSE difference (alternative - hybrid; > 0 means the hybrid is better)."""
    y = target(true_)
    eh = mean_preds["hybrid"] - y
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), size=(CFG["BOOTSTRAP"], len(y)))
    rmse = lambda e: np.sqrt(np.mean(e ** 2, axis=-1))
    rows = []
    for c in CONFIGS:
        if c == "hybrid":
            continue
        ec = mean_preds[c] - y
        diff_ = rmse(ec[idx]) - rmse(eh[idx])
        try:
            p = wilcoxon(np.abs(ec), np.abs(eh)).pvalue
        except ValueError:
            p = np.nan
        rows.append({"alternative": c, "diff_RMSE": float(rmse(ec) - rmse(eh)),
                     "CI95_low": float(np.percentile(diff_, 2.5)), "CI95_high": float(np.percentile(diff_, 97.5)),
                     "p_wilcoxon": float(p)})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p_wilcoxon"].fillna(1.0).values)
    return t


def degradation_signatures(df_tr, S):
    """Degradation vector of each training engine: mean of its last 10 cycles minus the mean
    of its first 10 (sensors standardised with the healthy state), clustered with K-Means
    (K = 2). FD003/FD004 have two failure modes (HPC and fan)."""
    Z = columns_z(S)
    Dv = np.array([e[Z].values[-10:].mean(0) - e[Z].values[:10].mean(0) for _, e in df_tr.groupby("engine")])
    km = KMeans(2, n_init=20, random_state=0).fit(Dv)
    return Dv, km.labels_, km.cluster_centers_, float(silhouette_score(Dv, km.labels_))
