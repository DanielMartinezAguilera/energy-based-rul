"""Physical quantities, Health Indicator, features and instability criterion
(Sec. 3.2, 3.2.6, 3.2.7, 4.4, 4.5). Everything here is CAUSAL: cycle t only uses cycles <= t."""
import numpy as np
import pandas as pd

from .config import CFG
from .data import columns_v, columns_z


# ==============================================================================
# 5. PHYSICAL QUANTITIES (Sec. 3.2)
# ==============================================================================
def filtered_state(df, S, span=None):
    """State of the engine at each cycle: CAUSAL exponential moving average of its whitened
    coordinates (it only uses cycles <= t). It filters measurement noise: with D sensors, the
    noise would add a chi-squared-type fluctuation to F that masks the degradation."""
    span = CFG["SPAN_EWMA"] if span is None else span
    V = columns_v(S)
    return df.groupby("engine")[V].transform(lambda c: c.ewm(span=span, adjust=True).mean()).values


def physical_quantities(mod, X, spectrum=False, batch=4096):
    keys = ["F", "E_conf", "F_lat", "E_arm", "grad_norm", "lambda_min", "latent_var", "rec_error", "p_h"]
    out = {k: [] for k in keys + (["eigenvalues"] if spectrum else [])}
    for i in range(0, len(X), batch):
        v = X[i:i + batch]
        ev = np.linalg.eigvalsh(mod.hessian(v))
        ec, fl = mod.confinement_energy(v), mod.latent_energy(v)
        out["F"].append(ec + fl)
        out["E_conf"].append(ec)
        out["F_lat"].append(fl)
        out["E_arm"].append(0.5 * np.sum(v ** 2, axis=1))        # harmonic well (M = 0)
        out["grad_norm"].append(np.linalg.norm(mod.gradient_F(v), axis=1))
        out["lambda_min"].append(ev[:, 0])
        out["latent_var"].append(mod.latent_variance(v).mean(1))
        out["rec_error"].append(np.mean((mod.reconstruction(v) - v) ** 2, axis=1))
        out["p_h"].append(mod.p_h(v))
        if spectrum:
            out["eigenvalues"].append(ev)
    return {k: np.concatenate(v) for k, v in out.items()}


# ==============================================================================
# 6. HEALTH INDICATOR, FEATURES AND INSTABILITY (Sec. 3.2.6, 3.2.7, 4.4, 4.5)
# ==============================================================================
def _ewm(series, groups, span):
    return series.groupby(groups).transform(lambda s: s.ewm(span=span, adjust=True).mean())


def _slope(t, y, groups, w):
    """Least-squares slope of y(t) over a causal window of w cycles."""
    d = pd.DataFrame({"t": t, "y": y, "ty": t * y, "tt": t * t, "g": groups})
    r = d.groupby("g")[["t", "y", "ty", "tt"]].rolling(w, min_periods=2).mean()
    r = r.reset_index(level=0, drop=True).sort_index()
    var = r["tt"] - r["t"] ** 2
    return ((r["ty"] - r["t"] * r["y"]) / var.replace(0, np.nan)).fillna(0.0)


def initial_state(df, S, n0):
    """v_0 of each engine: mean of its first n0 whitened observations."""
    return df.groupby("engine").head(n0).groupby("engine")[columns_v(S)].mean()


def build_features(df, S, phys, mod, n0, span=None):
    """Features per (engine, cycle). The state v_t is the filtered one (causal EWMA) and v_0
    the mean of the first n0 cycles of the same engine.

      HI          = F(v_t) - F(v_0)                       (Eq. 35)
      HI_conf     = E_conf(v_t) - E_conf(v_0)             (harmonic confinement part)
      HI_lat      = F_lat(v_t) - F_lat(v_0) = HI - HI_conf   (latent part)
      HI_arm      = 1/2||v_t||^2 - 1/2||v_0||^2           (harmonic well of the healthy state, M = 0:
                                                           squared Mahalanobis distance / 2)
      latent_dist = || p(h|v_t) - p(h|v_0) ||             (change of latent state)"""
    span = CFG["SPAN_EWMA"] if span is None else span
    v0 = initial_state(df, S, n0)
    V0 = v0.values
    ref = pd.DataFrame({"F": mod.free_energy(V0), "E_conf": mod.confinement_energy(V0),
                        "E_arm": 0.5 * np.sum(V0 ** 2, axis=1)}, index=v0.index)
    ph0 = pd.DataFrame(mod.p_h(V0), index=v0.index)
    out = df[["engine", "cycle", "RUL", "regime"]].copy()
    for k in ["F", "E_conf", "F_lat", "E_arm", "grad_norm", "lambda_min", "latent_var", "rec_error"]:
        out[k] = phys[k]
    m = out["engine"]
    out["HI"] = out["F"] - m.map(ref["F"])
    out["HI_conf"] = out["E_conf"] - m.map(ref["E_conf"])
    out["HI_lat"] = out["HI"] - out["HI_conf"]
    out["HI_arm"] = out["E_arm"] - m.map(ref["E_arm"])
    out["latent_dist"] = np.linalg.norm(phys["p_h"] - ph0.loc[m.values].values, axis=1)
    t = out["cycle"].astype(float)
    out["HI_slope"] = _slope(t, out["HI"], m, CFG["SLOPE_WINDOW"])
    out["HI_arm_slope"] = _slope(t, out["HI_arm"], m, CFG["SLOPE_WINDOW"])
    sens, delta = [], []
    z0 = df.groupby("engine").head(n0).groupby("engine")[columns_z(S)].mean()
    for s in S:
        out[f"{s}_ewm"] = _ewm(df[f"z_{s}"], m, span)
        out[f"{s}_delta"] = out[f"{s}_ewm"] - m.map(z0[f"z_{s}"])
        sens.append(f"{s}_ewm")
        delta.append(f"{s}_delta")
    groups = {"time": ["cycle"], "sensors": sens, "sensors_delta": delta,
              # F = E_conf + F_lat (Eq. 12): the latent layer offsets a large part of the confinement
              # (figure 08), so the regressor receives both components separately.
              "rbm": ["HI_conf", "HI_lat", "HI_slope", "grad_norm", "lambda_min", "latent_var",
                      "rec_error", "latent_dist"],
              "harmonic": ["HI_arm", "HI_arm_slope"]}
    return out, groups


ABLATION = {"sensors": ["time", "sensors"],
            "sensors_delta": ["time", "sensors_delta"],
            # Control: the BEST baseline plus the harmonic well of the healthy state (M = 0).
            "control_harmonic": ["time", "sensors_delta", "harmonic"],
            "rbm": ["time", "rbm"],
            # Proposal: the BEST baseline plus the GB-RBM quantities. Compared with the harmonic
            # control, it isolates what the latent layer (the non-quadratic potential) adds.
            "hybrid": ["time", "sensors_delta", "rbm"]}

INDICATORS = {"HI": "HI = F(v_t) − F(v_0)", "HI_conf": "Confinement HI", "HI_lat": "Latent HI",
              "HI_arm": "Harmonic HI (M = 0)", "latent_dist": "Latent distance",
              "lambda_min": "λ_min(H_F)", "grad_norm": "‖∇F‖", "latent_var": "Mean latent variance"}


def columns_for(groups, config_name):
    return None if config_name == "hi_isotonic" else [c for g in ABLATION[config_name] for c in groups[g]]


def indicator_quality(var, col, n_points=100):
    """Quality metrics of a health indicator (Coble and Hines, 2009):
      monotonicity  : mean over engines of |#(dx > 0) - #(dx < 0)| / (n - 1);
      trend         : |correlation| between the trajectories of pairs of engines, resampled
                      to life fraction; the minimum (original definition) and the mean are given;
      prognosability: exp(-std(x_final) / mean|x_final - x_initial|).
    All equal 1 for an ideal indicator."""
    mon, start, end, traj = [], [], [], []
    grid_ = np.linspace(0, 1, n_points)
    for _, e in var.groupby("engine"):
        y = e[col].values
        d = np.diff(y)
        mon.append(abs(int((d > 0).sum()) - int((d < 0).sum())) / max(len(d), 1))
        start.append(y[0])
        end.append(y[-1])
        traj.append(np.interp(grid_, np.linspace(0, 1, len(y)), y))
    C = np.abs(np.corrcoef(np.array(traj)))
    outside = C[~np.eye(len(C), dtype=bool)]
    start, end = np.array(start), np.array(end)
    return {"monotonicity": float(np.mean(mon)), "trend_min": float(np.nanmin(outside)),
            "trend_mean": float(np.nanmean(outside)),
            "prognosability": float(np.exp(-np.std(end) / np.mean(np.abs(end - start))))}


def instability_alarms(var, persistence=None):
    """Instability criterion (Sec. 3.2.6 and 4.5): loss of convexity is declared at the first
    cycle at which lambda_min(H_F) of the filtered state has been <= 0 for `persistence`
    consecutive cycles. Returns, per engine, whether there is an alarm, its cycle and the true
    RUL at that cycle."""
    persistence = CFG["ALARM_PERSISTENCE"] if persistence is None else persistence
    rows = []
    for mtr, e in var.groupby("engine"):
        neg = (e["lambda_min"].values <= 0).astype(int)
        streak = np.convolve(neg, np.ones(persistence, int), mode="valid") == persistence
        i = int(np.argmax(streak)) + persistence - 1 if streak.any() else -1
        rows.append({"engine": mtr, "alarm": i >= 0, "alarm_cycle": int(e["cycle"].values[i]) if i >= 0 else np.nan,
                     "RUL_alarm": float(e["RUL"].values[i]) if i >= 0 else np.nan,
                     "observed_cycles": len(e), "RUL_last": float(e["RUL"].values[-1])})
    return pd.DataFrame(rows)


def alarm_summary(al_tr, al_te):
    v = al_tr[al_tr["alarm"]]
    false_ = (v["alarm_cycle"] <= CFG["HEALTHY_CYCLES"]).sum()
    rul_bins = pd.cut(al_te["RUL_last"], [0, 25, 50, 75, 100, 125, 1000], right=False,
                      labels=["0–25", "25–50", "50–75", "75–100", "100–125", "≥125"])
    rate = al_te.groupby(rul_bins, observed=False)["alarm"].agg(["mean", "size"])
    return {"fraction_train_engines_with_alarm": float(al_tr["alarm"].mean()),
            "RUL_at_alarm_median": float(v["RUL_alarm"].median()) if len(v) else np.nan,
            "RUL_at_alarm_p25_p75": [float(v["RUL_alarm"].quantile(0.25)), float(v["RUL_alarm"].quantile(0.75))]
            if len(v) else [np.nan, np.nan],
            "alarms_in_healthy_phase_train": int(false_),
            "test_alarm_rate_by_true_RUL": {str(k): {"rate": float(r["mean"]) if r["size"] else np.nan,
                                                     "engines": int(r["size"])} for k, r in rate.iterrows()}}
