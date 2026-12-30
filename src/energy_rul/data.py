"""Reading NASA C-MAPSS and preprocessing (Sec. 3.3.1, 3.3.2, 4.1, 4.2)."""
import numpy as np
import pandas as pd

from .config import ALL_SENSORS, CFG, COLS


# ==============================================================================
# 1. READING C-MAPSS (Sec. 4.1)
# ==============================================================================
def read_subset(ds):
    """train: every engine runs until failure -> RUL = final_cycle - cycle.
    test : the series is cut before failure; RUL_FD00X.txt gives the RUL at the last
           observed cycle -> RUL = final_RUL + (final_cycle - cycle)."""
    d = CFG["DATA_DIR"]
    read_ = lambda n: pd.read_csv(d / f"{n}_{ds}.txt", sep=r"\s+", header=None, names=COLS)
    train, test = read_("train"), read_("test")
    rul_final = pd.read_csv(d / f"RUL_{ds}.txt", header=None)[0].values
    assert test["engine"].nunique() == len(rul_final), "RUL_FD00X does not match the number of test engines"
    train["RUL"] = train.groupby("engine")["cycle"].transform("max") - train["cycle"]
    last_ = test.groupby("engine")["cycle"].transform("max")
    test["RUL"] = test["engine"].map(dict(zip(range(1, len(rul_final) + 1), rul_final))) \
        + (last_ - test["cycle"])
    return train, test


# ==============================================================================
# 2. PREPROCESSING (Sec. 3.3.1, 3.3.2, 4.2)
# ==============================================================================
def assign_regime(train, test):
    """Operating regimes (Sec. 3.3.1, Eq. 39). The three operating settings take discrete
    values with minimal noise, so rounding (altitude to 1 kft, Mach to 0.01, TRA to 1)
    identifies the regimes EXACTLY: 1 in FD001/FD003 and 6 in FD002/FD004.
    Equivalent to K-Means with K = 6, but without randomness or a choice of K."""
    key_ = lambda d: list(zip(d.op1.round(0), d.op2.round(2), d.op3.round(0)))
    k_tr, k_te = key_(train), key_(test)
    codes = {k: i for i, k in enumerate(sorted(set(k_tr)))}
    new = set(k_te) - set(codes)
    assert not new, f"Test regime not seen in train: {new}"
    train["regime"] = [codes[k] for k in k_tr]
    test["regime"] = [codes[k] for k in k_te]
    return {i: k for k, i in codes.items()}


def preprocess(ds, healthy_cycles):
    """Return train/test with three representations of the D selected sensors:
      s#   : raw values;
      z_s# : Z-score with the mean and std of the HEALTHY training state, per regime
             (sensor features of the regressor);
      v_s# : ZCA-cor whitened coordinates, v = R^{-1/2} z, with R the correlation matrix
             of the HEALTHY training state, per regime (input of the GB-RBM).

    Why whiten (Sec. 3.3.2, Eq. 40). The Hamiltonian (Eqs. 5-6) assumes unit variance in
    EVERY direction of sensor space. With a Z-score each sensor has variance 1, but the
    sensors are correlated and the healthy covariance has directions with variance far
    below 1, which a GB-RBM with sigma = 1 cannot represent. After whitening, the healthy
    calibration state has exactly identity covariance and the assumption holds by
    construction.

    Why ZCA-cor. Among all whitening transformations, ZCA-cor maximises the correlation of
    each whitened coordinate with its standardised sensor (Kessy, Lewin and Strimmer, 2018),
    so v_s# still represents sensor s#. Moreover, the GB-RBM family is invariant to
    rotations of v (W -> QW, a -> Qa), so the free energy, the Hessian and the likelihood do
    not depend on which whitening transformation is chosen: only the labels of the
    coordinates change.

    Test data are never used to estimate any statistic."""
    train, test = read_subset(ds)
    regimes = assign_regime(train, test)
    std_within = train.groupby("regime")[ALL_SENSORS].std().mean()
    S = [s for s in ALL_SENSORS if std_within[s] > CFG["TOL_STD_SENSOR"]]
    Z, V = [f"z_{s}" for s in S], [f"v_{s}" for s in S]
    train = train.sort_values(["engine", "cycle"]).reset_index(drop=True)
    test = test.sort_values(["engine", "cycle"]).reset_index(drop=True)
    healthy = (train["cycle"] <= healthy_cycles).values
    for df in (train, test):
        df[S] = df[S].astype(float)
        df[Z + V] = np.nan
    stat = {}
    for r in sorted(train["regime"].unique()):
        ref = train.loc[healthy & (train["regime"] == r).values, S].values
        mu = ref.mean(0)
        sd = ref.std(0, ddof=1)
        sd = np.where(sd > 0, sd, 1.0)
        R = np.cov((ref - mu) / sd, rowvar=False)              # healthy correlation matrix
        ev, U = np.linalg.eigh(R)
        ev_c = np.maximum(ev, CFG["EPS_EIGENVALUE"] * ev.max())
        T = U @ np.diag(ev_c ** -0.5) @ U.T                    # R^{-1/2} (symmetric)
        for df in (train, test):
            i = (df["regime"] == r).values
            z = (df.loc[i, S].values - mu) / sd
            df.loc[i, Z] = z
            df.loc[i, V] = z @ T
        vs = train.loc[healthy & (train["regime"] == r).values, V].values
        stat[int(r)] = {"condition": regimes[r], "n_healthy_samples": int(len(ref)),
                        "mean": dict(zip(S, mu.round(6))), "std": dict(zip(S, sd.round(6))),
                        "healthy_correlation_eigenvalues": ev.round(6).tolist(),
                        "condition_number": float(ev.max() / max(ev.min(), 1e-300)),
                        "max_deviation_identity_after_whitening":
                            float(np.abs(np.cov(vs, rowvar=False) - np.eye(len(S))).max())}
    # Out-of-sample check: first cycles of the TEST engines (not used for fitting).
    start_te = (test["cycle"] <= healthy_cycles).values
    ev_te = np.linalg.eigvalsh(np.cov(test.loc[start_te, V].values, rowvar=False))
    info = {"n_regimes": len(regimes), "sensors": S,
            "discarded": [s for s in ALL_SENSORS if s not in S],
            "std_within_regime": std_within.round(5).to_dict(), "normalisation": stat,
            "engines_train": int(train.engine.nunique()), "engines_test": int(test.engine.nunique()),
            "healthy_cycles": healthy_cycles, "healthy_samples": int(healthy.sum()),
            "whitened_cov_eigenvalues_test_start": ev_te.round(4).tolist()}
    return train, test, S, healthy, info


def columns_v(S):
    return [f"v_{s}" for s in S]


def columns_z(S):
    return [f"z_{s}" for s in S]
