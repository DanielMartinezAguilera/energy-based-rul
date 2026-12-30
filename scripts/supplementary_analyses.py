"""Supplementary analyses of the thesis (Sections 5.3.2, 5.4.2 and 5.5.3).

They are computed from the outputs saved by the main pipeline, without retraining or
modifying any model:

  1. Sensitivity of the instability criterion to the number P of consecutive cycles with
     lambda_min <= 0 (with P = 5 it reproduces 09_alarms_train.csv engine by engine).
  2. Engines whose initial state is non-convex (mean lambda_min of their first ten cycles
     <= 0) and their association with the degradation branch, obtained with the same
     signature clustering as the main pipeline (K-means, K = 2), using Fisher's exact test.

Usage:
    python scripts/supplementary_analyses.py [RESULTS_DIR] [CMAPSS_DATA_DIR]

RESULTS_DIR defaults to results/ and CMAPSS_DATA_DIR to data/CMaps. It writes
supplementary_persistence.csv and supplementary_branches.csv into RESULTS_DIR.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
SENSORS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]   # Section 4.2
T_S, N_INI = 30, 10                                              # Sections 4.2 and 4.4
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


def alarm_cycle(lam, P):
    """First cycle t* (counted from 1) with lambda_min <= 0 in the P cycles ending at t*."""
    streak = 0
    for i, x in enumerate(lam):
        streak = streak + 1 if x <= 0 else 0
        if streak >= P:
            return i + 1
    return None


def signatures(data_dir, ds):
    """Degradation vector of each engine (mean of the last ten cycles minus that of the first
    ten) on readings standardised per regime with the healthy state (Section 4.7)."""
    X = np.loadtxt(f"{data_dir}/train_{ds}.txt")
    df = pd.DataFrame(X[:, :5], columns=["engine", "cycle", "u1", "u2", "u3"])
    cols = [f"s{s}" for s in SENSORS]
    for s in SENSORS:
        df[f"s{s}"] = X[:, 4 + s]
    df["regime"] = list(zip(np.round(df.u1), np.round(df.u2, 2), np.round(df.u3)))  # Eq. 39
    healthy = df[df.cycle <= T_S]
    mu = healthy.groupby("regime")[cols].mean()
    sd = healthy.groupby("regime")[cols].std(ddof=0)
    z = (df[cols].values - mu.loc[df.regime].values) / sd.loc[df.regime].values
    zdf = pd.DataFrame(z, columns=cols)
    zdf["engine"], zdf["cycle"] = df.engine.values, df.cycle.values
    f = zdf.sort_values(["engine", "cycle"]).groupby("engine")[cols].apply(
        lambda g: g.values[-N_INI:].mean(0) - g.values[:N_INI].mean(0))
    return np.vstack(f.values), f.index.values


def main(results_dir, data_dir):
    rows_p, rows_b = [], []
    sig_fd001, _ = signatures(data_dir, "FD001")
    hpc_dir = sig_fd001.mean(0) / np.linalg.norm(sig_fd001.mean(0))
    for ds in SUBSETS:
        v = pd.read_csv(f"{results_dir}/{ds}/cache/features_train_seed0.csv.gz").sort_values(["engine", "cycle"])
        ref = pd.read_csv(f"{results_dir}/{ds}/09_alarms_train.csv").set_index("engine")
        # 1. Sensitivity to the persistence
        for P in (1, 3, 5, 10):
            res = []
            for m, g in v.groupby("engine"):
                t = alarm_cycle(g["lambda_min"].values, P)
                res.append((m, t is not None, t, g["RUL"].values[t - 1] if t else np.nan))
            o = pd.DataFrame(res, columns=["engine", "alarm", "cycle", "RUL"]).set_index("engine")
            if P == 5:
                assert (o.alarm == ref.alarm).all()
                assert np.allclose(o.loc[o.alarm, "cycle"], ref.loc[ref.alarm, "alarm_cycle"])
            a = o[o.alarm]
            rows_p.append(dict(subset=ds, P=P, engines=len(o), alarm_fraction=len(a) / len(o),
                               RUL_median=a.RUL.median(), RUL_p25=a.RUL.quantile(.25),
                               RUL_p75=a.RUL.quantile(.75), alarms_healthy_phase=int((a.cycle <= T_S).sum())))
        # 2. Initial convexity and degradation branch
        S, engines = signatures(data_dir, ds)
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(S)
        cos = [float(c @ hpc_dir / np.linalg.norm(c)) for c in km.cluster_centers_]
        is_hpc = km.labels_ == int(np.argmax(cos))
        non_convex = v.groupby("engine").apply(lambda d: d.lambda_min.values[:N_INI].mean() <= 0).reindex(engines).values
        table = np.array([[np.sum(~is_hpc & ~non_convex), np.sum(~is_hpc & non_convex)],
                          [np.sum(is_hpc & ~non_convex), np.sum(is_hpc & non_convex)]])
        odds, p = fisher_exact(table)
        false_ = ref.alarm & (ref.alarm_cycle <= T_S)
        nc = pd.Series(non_convex, index=engines)
        rows_b.append(dict(subset=ds, silhouette=silhouette_score(S, km.labels_),
                           cosine_centroids_FD001_signature=np.round(cos, 3).tolist(),
                           branch_nonHPC_convex=table[0, 0], branch_nonHPC_nonconvex=table[0, 1],
                           branch_HPC_convex=table[1, 0], branch_HPC_nonconvex=table[1, 1],
                           p_fisher=p, odds_ratio=odds, nonconvex_at_start=int(non_convex.sum()),
                           alarms_healthy_phase=int(false_.sum()),
                           alarms_healthy_phase_in_nonconvex=int((false_ & nc.reindex(false_.index)).sum())))
    pd.DataFrame(rows_p).to_csv(f"{results_dir}/supplementary_persistence.csv", index=False)
    pd.DataFrame(rows_b).to_csv(f"{results_dir}/supplementary_branches.csv", index=False)
    print(pd.DataFrame(rows_p).round(3).to_string(index=False))
    print(pd.DataFrame(rows_b).round(4).to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if len(args) > 0 else ROOT / "results", args[1] if len(args) > 1 else ROOT / "data" / "CMaps")
