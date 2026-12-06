"""Full study of one C-MAPSS subset: calibration, GB-RBM selection and training, equation
checks, physics, hybrid regression over all seeds, analyses and figures."""
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import CFG, CONFIGS, fingerprint, log, read_json, save_json, set_log_file
from .data import columns_v, preprocess
from .gbrbm import GBRBM, nll_references, select_model, train_cd, train_ml
from .physics import (INDICATORS, build_features, columns_for, filtered_state, indicator_quality,
                      instability_alarms, alarm_summary, physical_quantities)
from .plots import *  # noqa: F401,F403  (fig_* functions and taylor_HI)
from .regression import (cross_validation, degradation_signatures, fit_and_evaluate, permutation_importance_cv,
                         select_hyperparameters, statistical_comparison)
from .verification import verify_equations

TRAINING_KEYS = ["TOL_STD_SENSOR", "EPS_EIGENVALUE", "VAL_FRACTION_RBM", "STD_INIT_W", "LBFGS_MAXITER",
                 "LBFGS_MEMORY", "LBFGS_GTOL", "LBFGS_FTOL", "PATIENCE_LBFGS", "TOL_IMPROVEMENT"]


def validation_split(df_tr, seed):
    """Training engines held out to validate the GB-RBM (different for each seed)."""
    rng = np.random.default_rng(seed)
    engines = np.sort(df_tr["engine"].unique())
    val = rng.choice(engines, int(round(CFG["VAL_FRACTION_RBM"] * len(engines))), replace=False)
    return df_tr["engine"].isin(val).values


def rbm_data(df_tr, S, seed):
    """GB-RBM samples: the WHOLE life of the training engines (from healthy to failure).
    After whitening, the noise of the healthy state has identity covariance, so each latent
    configuration h represents a degradation state with mean a + W h and the same noise as
    the healthy state: the sigma = 1 assumption of Eq. 5 holds."""
    is_val = validation_split(df_tr, seed)
    V = columns_v(S)
    return df_tr.loc[~is_val, V].values, df_tr.loc[is_val, V].values, df_tr.loc[is_val, "engine"].values


def load_model(path):
    P = np.load(path)
    mod = GBRBM(P["W"].shape[0], P["W"].shape[1])
    mod.W, mod.a, mod.b = P["W"], P["a"], P["b"]
    return mod


def final_model(ds, df_tr, S, healthy_cycles, M, l2, seed, C):
    """GB-RBM by exact ML with the chosen (M, l2), for one seed (cached on disk)."""
    key_ = fingerprint(*TRAINING_KEYS, extra=[ds, healthy_cycles, M, l2, seed])
    p = C / f"gbrbm_{key_}.npz"
    if CFG["USE_CACHE"] and p.exists():
        return load_model(p), pd.read_csv(C / f"hist_{key_}.csv"), read_json(C / f"info_{key_}.json")
    X_tr, X_val, _ = rbm_data(df_tr, S, seed)
    mod, hist, inf = train_ml(X_tr, X_val, M, l2, seed)
    np.savez(p, W=mod.W, a=mod.a, b=mod.b, sensors=np.array(S))
    hist.to_csv(C / f"hist_{key_}.csv", index=False)
    save_json(inf, C / f"info_{key_}.json")
    return mod, hist, inf


def physics_channel(mod, df_tr, df_te, S, n0=None, span=None, spectrum=False):
    """Filtered state -> physical quantities -> features, for train and test."""
    n0 = CFG["REFERENCE_CYCLES"] if n0 is None else n0
    st_tr, st_te = filtered_state(df_tr, S, span), filtered_state(df_te, S, span)
    phys_tr = physical_quantities(mod, st_tr, spectrum=spectrum)
    phys_te = physical_quantities(mod, st_te)
    feat_tr, groups = build_features(df_tr, S, phys_tr, mod, n0, span)
    feat_te, _ = build_features(df_te, S, phys_te, mod, n0, span)
    return {"st_tr": st_tr, "st_te": st_te, "phys_tr": phys_tr, "phys_te": phys_te,
            "feat_tr": feat_tr, "feat_te": feat_te, "groups": groups}


def evaluate_config(c, config_name, seed, params):
    cols = columns_for(c["groups"], config_name)
    p = None if config_name == "hi_isotonic" else params[config_name]
    r = fit_and_evaluate(c["feat_tr"], c["feat_te"], config_name, cols, seed, p)
    r["cv"] = cross_validation(c["feat_tr"], config_name, cols, seed, p)
    return r


def run_subset(ds):
    t0 = time.time()
    out = CFG["RESULTS_DIR"] / ds
    F, C = out / "figures", out / "cache"
    F.mkdir(parents=True, exist_ok=True)
    C.mkdir(parents=True, exist_ok=True)
    (out / "log.txt").write_text("", encoding="utf-8")
    set_log_file(out / "log.txt")
    log(f"\n{'=' * 78}\n {ds}   ({time.strftime('%d/%m/%Y %H:%M:%S')})\n{'=' * 78}")

    # ---------- 1-2. data and calibration ----------
    df_tr, df_te, S, healthy, info = preprocess(ds, CFG["HEALTHY_CYCLES"])
    save_json(info, out / "01_preprocessing.json")
    log(f"  Regimes: {info['n_regimes']} | D = {len(S)} sensors: {', '.join(S)}")
    log(f"  Discarded: {', '.join(info['discarded'])}")
    log(f"  Train: {info['engines_train']} engines ({len(df_tr)} cycles) | test: {info['engines_test']} engines | "
        f"healthy calibration samples: {info['healthy_samples']}")
    ev = info["whitened_cov_eigenvalues_test_start"]
    log(f"  Whitening checked on the first TEST cycles: covariance eigenvalues in "
        f"[{min(ev):.2f}, {max(ev):.2f}] (ideal: 1)")
    fig_preprocessing(df_tr, S, info, ds, F / "00_preprocessing.png")
    fig_calibration(df_tr, S, healthy, info, ds, F / "01_calibration.png")

    # ---------- 5. model selection (seed 0) ----------
    X_tr0, X_val0, eng_val0 = rbm_data(df_tr, S, 0)
    refs = nll_references(X_tr0, X_val0)
    log(f"  [Selection of M and λ by exact validation NLL ({len(np.unique(eng_val0))} engines)]")
    log(f"    references: isotropic Gaussian (M = 0) = {refs['gaussian_isotropic_M0']:.4f}, "
        f"full-covariance Gaussian = {refs['gaussian_full_cov']:.4f} nats/sample")
    h_sel = fingerprint(*TRAINING_KEYS, "HEALTHY_CYCLES", "GRID_M", "GRID_L2", "M_MAX", "L2_MIN", extra=ds)
    p_sel, p_ch = out / "02_model_selection.csv", out / "02_chosen_model.json"
    if CFG["USE_CACHE"] and p_sel.exists() and p_ch.exists() and read_json(p_ch).get("fingerprint") == h_sel:
        table_sel, choice_ = pd.read_csv(p_sel), read_json(p_ch)
        log("    (selection recovered from the cache)")
    else:
        table_sel, picked = select_model(X_tr0, X_val0, eng_val0)
        table_sel.to_csv(p_sel, index=False)
        choice_ = {"M": int(picked["M"]), "l2": float(picked["l2"]), "nll_val": float(picked["nll_val"]),
                    "best_nll_grid": float(table_sel["nll_val"].min()), "references": refs,
                    "rule": "1 standard error (paired, grouped by engine): smallest M and, for equal M, largest λ",
                    "fingerprint": h_sel}
        save_json(choice_, p_ch)
    M, l2 = choice_["M"], choice_["l2"]
    log(f"  -> Chosen: M = {M}, λ = {l2:.0e} (NLL val {choice_['nll_val']:.4f}; best in the grid "
        f"{choice_['best_nll_grid']:.4f}; full Gaussian {refs['gaussian_full_cov']:.4f})")
    fig_model_selection(table_sel, refs, choice_, ds, F / "02_model_selection.png")

    # ---------- final model, seed 0: verification and algorithms ----------
    mod0, hist0, inf0 = final_model(ds, df_tr, S, CFG["HEALTHY_CYCLES"], M, l2, 0, C)
    log(f"  [Seed 0] GB-RBM: {inf0['iterations']} L-BFGS iterations (best {inf0['best_iteration']}), "
        f"stop: {inf0['stop']}; NLL val {inf0['nll_val']:.4f}; s_max {inf0['s_max']:.3f}")
    checks = verify_equations(mod0, df_tr[columns_v(S)].values)
    save_json(checks, out / "03_equation_checks.json")
    log(f"  Verification: Eq.18 {checks['max_error_gradient_eq18']:.1e} | Eq.24 {checks['max_error_hessian_eq24']:.1e} | "
        f"fluct.-resp. {checks['fluctuation_response_error']:.1e} | log Z {checks['error_logZ']:.1e} | blocks "
        f"{checks['block_enumeration_error']:.1e} | grad. ML {checks['max_error_exact_NLL_gradient']:.1e} | "
        f"bound holds (slack {checks['bound_slack']:.3f}) | λ_min far from the data ∈ "
        f"[{checks['lambda_min_far_from_data'][0]:.6f}, {checks['lambda_min_far_from_data'][1]:.6f}] | "
        f"SVD eigenvector residual {checks['mean_residual_svd_eigenvector']:.3f}")

    log("  [Comparison of training algorithms (same M and λ, seed 0)]")
    rows_alg = [dict(inf0)]
    for kind, k in CFG["CD_VARIANTS"]:
        key_ = fingerprint(*TRAINING_KEYS, "LR_CD", "BATCH_CD", "MAX_EPOCHS_CD", "EVAL_EVERY_CD", "PATIENCE_CD",
                       extra=[ds, CFG["HEALTHY_CYCLES"], M, l2, kind, k])
        p = C / f"cd_{key_}.json"
        if CFG["USE_CACHE"] and p.exists():
            inf = read_json(p)
        else:
            _, _, inf = train_cd(X_tr0, X_val0, M, l2, kind, k, 0)
            save_json(inf, p)
        rows_alg.append(inf)
        log(f"    {inf['variant']:8s}: NLL val {inf['nll_val']:.4f} (exact ML {inf0['nll_val']:.4f}), "
            f"s_max {inf['s_max']:.3f}, {inf['iterations']} epochs, {inf['seconds']:.0f} s")
    table_alg = pd.DataFrame(rows_alg)
    table_alg.to_csv(out / "03_algorithms.csv", index=False)
    fig_algorithms(hist0, table_alg, ds, F / "03_algorithms.png")
    fig_generative(mod0, df_tr[columns_v(S)].values, S, ds, F / "04_generative_validation.png")

    # ---------- 6-7. physics and features (seed 0) ----------
    c0 = physics_channel(mod0, df_tr, df_te, S, spectrum=True)
    feat_tr, feat_te, groups = c0["feat_tr"], c0["feat_te"], c0["groups"]
    feat_tr[["engine", "cycle", "RUL", "regime", "HI", "HI_conf", "HI_lat", "HI_arm", "lambda_min",
            "latent_dist"]].to_csv(C / "features_train_seed0.csv.gz", index=False)

    # ---------- 8. regressor hyperparameters (seed 0, cached) ----------
    log("  [Regressor hyperparameters by grouped CV (train only)]")
    h_hp = fingerprint("GBR_FIXED", "GBR_GRID", "FOLDS_CV", "CUTS_PER_ENGINE", "RUL_MAX", "REFERENCE_CYCLES",
                  "SPAN_EWMA", "SLOPE_WINDOW", "HEALTHY_CYCLES", *TRAINING_KEYS, extra=[ds, M, l2])
    p_hp = out / "04_regressor_hyperparameters.json"
    if CFG["USE_CACHE"] and p_hp.exists() and read_json(p_hp).get("fingerprint") == h_hp:
        params = {k: v for k, v in read_json(p_hp).items() if k != "fingerprint"}
        log("    (recovered from the cache)")
    else:
        params, table_hp = select_hyperparameters(feat_tr, groups, 0)
        table_hp.to_csv(out / "04_regressor_grid.csv", index=False)
        save_json({**params, "fingerprint": h_hp}, p_hp)

    # ---------- regression: all seeds ----------
    # sensors, sensors_delta and control_harmonic do NOT depend on the GB-RBM: computed once.
    rows_met, preds, res0 = [], {c: [] for c in CONFIGS}, {}
    fixed = ["sensors", "sensors_delta", "control_harmonic"]
    for seed_ in CFG["SEEDS"]:
        if seed_ == 0:
            mod, inf, c = mod0, inf0, c0
        else:
            mod, _, inf = final_model(ds, df_tr, S, CFG["HEALTHY_CYCLES"], M, l2, seed_, C)
            c = physics_channel(mod, df_tr, df_te, S)
        log(f"  [Seed {seed_}] GB-RBM: best it. {inf['best_iteration']}/{inf['iterations']}, "
            f"NLL val {inf['nll_val']:.4f}, s_max {inf['s_max']:.3f}")
        for config_name in CONFIGS:
            if seed_ != 0 and config_name in fixed:
                r = res0[config_name]
            else:
                r = evaluate_config(c, config_name, seed_, params)
            if seed_ == 0:
                res0[config_name] = r
            preds[config_name].append(r["pred"])
            rows_met.append({"dataset": ds, "seed": seed_, "config": config_name, **r["capped"],
                              **{f"{k}_uncapped": v for k, v in r["uncapped"].items()},
                              "CV_RMSE": r["cv"]["RMSE"], "CV_Score": r["cv"]["Score"],
                              "depends_on_GBRBM": config_name not in fixed,
                              "rbm_nll_val": inf["nll_val"], "rbm_s_max": inf["s_max"]})
            log(f"    {config_name:17s} test RMSE = {r['capped']['RMSE']:6.2f}  Score = {r['capped']['Score']:9.1f}"
                f" | CV RMSE = {r['cv']['RMSE']:6.2f}{'  (does not depend on the seed)' if seed_ != 0 and config_name in fixed else ''}")
    met = pd.DataFrame(rows_met)
    met.to_csv(out / "05_metrics_per_seed.csv", index=False)
    true_ = res0["hybrid"]["true"]
    mean_preds = {k: np.mean(v, axis=0) for k, v in preds.items()}
    pd.DataFrame({"engine": res0["hybrid"]["engine"], "RUL_true": true_,
                  **{f"pred_{k}": v for k, v in mean_preds.items()}}).to_csv(out / "06_test_predictions.csv", index=False)

    # ---------- 9. analysis ----------
    log("  [Analysis: statistical comparison, importance, instability, indicators, sensitivity]")
    comp = statistical_comparison(mean_preds, true_)
    comp.to_csv(out / "07_statistical_comparison.csv", index=False)
    for _, f in comp.iterrows():
        log(f"    hybrid vs {f['alternative']:17s}: ΔRMSE = {f['diff_RMSE']:+.2f} "
            f"[{f['CI95_low']:+.2f}, {f['CI95_high']:+.2f}], p(Holm) = {f['p_holm']:.3g}")
    imp = permutation_importance_cv(feat_tr, groups, params["hybrid"], 0)
    imp.to_csv(out / "08_permutation_importance.csv", index=False)
    al_tr, al_te = instability_alarms(feat_tr), instability_alarms(feat_te)
    al_tr.to_csv(out / "09_alarms_train.csv", index=False)
    al_te.to_csv(out / "09_alarms_test.csv", index=False)
    res_al = alarm_summary(al_tr, al_te)
    cal = {k: indicator_quality(feat_tr, k) for k in INDICATORS}
    Dv, lab, centres, sil = degradation_signatures(df_tr, S)
    simple_approx, taylor = taylor_HI(mod0, c0["st_tr"], feat_tr, df_tr, S, CFG["REFERENCE_CYCLES"])

    sens = []

    def record(param, value, r):
        sens.append({"parameter": param, "value": value, "test_RMSE": r["capped"]["RMSE"], "CV_RMSE": r["cv"]["RMSE"]})
        log(f"    {param} = {value:3d}: test RMSE {r['capped']['RMSE']:.2f}, CV {r['cv']['RMSE']:.2f}")

    for cs in CFG["SENS_HEALTHY_CYCLES"]:
        if cs == CFG["HEALTHY_CYCLES"]:
            record("healthy_cycles", cs, res0["hybrid"])
            continue
        d_tr, d_te, S2, _, _ = preprocess(ds, cs)
        m2, _, _ = final_model(ds, d_tr, S2, cs, M, l2, 0, C)
        record("healthy_cycles", cs, evaluate_config(physics_channel(m2, d_tr, d_te, S2), "hybrid", 0, params))
    for n0 in CFG["SENS_REFERENCE_CYCLES"]:
        if n0 == CFG["REFERENCE_CYCLES"]:
            record("reference_cycles", n0, res0["hybrid"])
            continue
        ftr, g2 = build_features(df_tr, S, c0["phys_tr"], mod0, n0)
        fte, _ = build_features(df_te, S, c0["phys_te"], mod0, n0)
        record("reference_cycles", n0, evaluate_config({"feat_tr": ftr, "feat_te": fte, "groups": g2}, "hybrid", 0, params))
    for sp in CFG["SENS_SPAN"]:
        if sp == CFG["SPAN_EWMA"]:
            record("span_ewma", sp, res0["hybrid"])
            continue
        record("span_ewma", sp, evaluate_config(physics_channel(mod0, df_tr, df_te, S, span=sp), "hybrid", 0, params))
    sens = pd.DataFrame(sens)
    sens.to_csv(out / "10_sensitivity.csv", index=False)

    # ---------- physics summary ----------
    lam = feat_tr["lambda_min"]
    first = (feat_tr.groupby("engine").cumcount() < 10).values
    early = feat_tr["RUL"].values > 100
    r2 = lambda a, b: float(1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2))
    physics = {
        "M": M, "l2": l2, "s_max": float(mod0.singular_values()[0]),
        "n_singular_values_above_2": int((mod0.singular_values() >= 2).sum()),
        "convexity_bound": float(mod0.convexity_bound()), "lambda_min_minimum": float(lam.min()),
        "fraction_nonconvex_cycles_train": float((lam <= 0).mean()),
        "fraction_engines_with_nonconvex_cycle": float(feat_tr.groupby("engine")["lambda_min"].min().le(0).mean()),
        "lambda_min_mean_first_10_cycles": float(lam[first].mean()),
        "lambda_min_mean_last_10_cycles": float(lam[(feat_tr["RUL"] < 10).values].mean()),
        "latent_var_mean_first_10_cycles": float(feat_tr.loc[first, "latent_var"].mean()),
        "spearman_HI_RUL": float(spearmanr(feat_tr["HI"], feat_tr["RUL"])[0]),
        "spearman_HI_RUL_last_125": float(spearmanr(feat_tr.loc[feat_tr.RUL < 125, "HI"],
                                                       feat_tr.loc[feat_tr.RUL < 125, "RUL"])[0]),
        "HI_median_last_cycle": float(feat_tr.loc[feat_tr["RUL"] == 0, "HI"].median()),
        "fraction_confinement_compensated_at_failure": float(
            -feat_tr.loc[feat_tr["RUL"] == 0, "HI_lat"].median() / feat_tr.loc[feat_tr["RUL"] == 0, "HI_conf"].median()),
        "taylor_R2_simple_approx_early": r2(feat_tr["HI"].values[early], simple_approx[early]),
        "taylor_R2_full_early": r2(feat_tr["HI"].values[early], taylor[early]),
        "taylor_R2_simple_approx_total": r2(feat_tr["HI"].values, simple_approx),
        "taylor_R2_full_total": r2(feat_tr["HI"].values, taylor),
        "silhouette_signatures_K2": sil, "indicator_quality": cal, "instability_criterion": res_al,
    }

    # ---------- figures ----------
    log("  [Figures]")
    fig_HI_population(feat_tr, ds, F / "05_HI_population.png")
    fig_trajectories(feat_tr, "HI", r"$HI(t)=F(v_t)-F(v_0)$", f"{ds} · Health Indicator per engine (train)",
                     F / "06_HI_engines.png")
    fig_HI_bins(feat_tr, info, ds, F / "07_HI_bins.png")
    fig_decomposition(feat_tr, ds, F / "08_energy_decomposition.png")
    fig_taylor(feat_tr, simple_approx, taylor, ds, F / "09_taylor_approximation.png")
    fig_trajectories(feat_tr, "lambda_min", r"$\lambda_{\min}(H_F)$", f"{ds} · Minimum curvature of the Hessian per engine (train)",
                     F / "10_lambda_min_engines.png", bound=mod0.convexity_bound())
    fig_lambda_population(feat_tr, mod0.convexity_bound(), ds, F / "11_lambda_min_population.png")
    fig_hessian_spectrum(feat_tr, c0["phys_tr"]["eigenvalues"], ds, F / "12_hessian_spectrum.png")
    fig_latent_map(feat_tr, c0["phys_tr"], ds, F / "13_latent_map.png")
    fig_force_field(mod0, df_tr[columns_v(S)].values, c0["st_tr"], feat_tr, ds, F / "14_force_field.png")
    fig_surface(mod0, df_tr[columns_v(S)].values, c0["st_tr"], feat_tr, ds, F / "15_F_surface.png")
    fig_singular_values(mod0, ds, F / "16_singular_values.png")
    physics.update(fig_unstable_direction(mod0, c0["st_tr"], feat_tr, S, ds, F / "17_unstable_direction.png"))
    fig_alarms(al_tr, al_te, ds, F / "18_instability_criterion.png")
    fig_quality(cal, ds, F / "19_indicator_quality.png")
    fig_signatures(Dv, lab, centres, sil, S, ds, F / "20_degradation_signatures.png")
    fig_test(res0["hybrid"], ds, F / "21_hybrid_test.png")
    fig_test_trajectories(feat_te, res0["hybrid"], ds, F / "22_test_trajectories.png")
    fig_error_by_bin(mean_preds, true_, ds, F / "23_error_by_bin.png")
    fig_importance(imp, ds, F / "24_permutation_importance.png")
    fig_comparison(mean_preds, true_, comp, ds, F / "25_statistical_comparison.png")
    fig_sensitivity(sens, ds, F / "26_sensitivity.png")
    save_json(physics, out / "11_physics_summary.json")
    hist0.to_csv(out / "12_training_history.csv", index=False)
    np.savez(out / "13_gbrbm_parameters.npz", W=mod0.W, a=mod0.a, b=mod0.b, sensors=np.array(S))

    log(f"  Physics: λ_min {physics['lambda_min_mean_first_10_cycles']:.3f} (start) -> "
        f"{physics['lambda_min_mean_last_10_cycles']:.3f} (failure); non-convex cycles "
        f"{100 * physics['fraction_nonconvex_cycles_train']:.1f} %; alarm in "
        f"{100 * res_al['fraction_train_engines_with_alarm']:.0f} % of the engines with median lead time "
        f"{res_al['RUL_at_alarm_median']:.0f} cycles ({res_al['alarms_in_healthy_phase_train']} in the healthy phase)")
    log(f"  {ds} finished in {(time.time() - t0) / 60:.1f} min")


def regenerate_figures(ds):
    """Redraw every figure of a subset from the saved results, without retraining the
    GB-RBM or repeating the seed loop. Figures 00-20 depend only on the data and on the
    seed-0 model; figures 21-22 refit the seed-0 hybrid regressor with the saved
    hyperparameters (deterministic), and 23-26 are read from the saved tables.
    Useful to adjust the formatting of the figures."""
    out = CFG["RESULTS_DIR"] / ds
    F = out / "figures"
    df_tr, df_te, S, healthy, info = preprocess(ds, CFG["HEALTHY_CYCLES"])
    mod0 = load_model(out / "13_gbrbm_parameters.npz")
    choice_, table_sel = read_json(out / "02_chosen_model.json"), pd.read_csv(out / "02_model_selection.csv")
    hist0, table_alg = pd.read_csv(out / "12_training_history.csv"), pd.read_csv(out / "03_algorithms.csv")
    c0 = physics_channel(mod0, df_tr, df_te, S, spectrum=True)
    feat_tr, feat_te = c0["feat_tr"], c0["feat_te"]
    V = columns_v(S)
    fig_preprocessing(df_tr, S, info, ds, F / "00_preprocessing.png")
    fig_calibration(df_tr, S, healthy, info, ds, F / "01_calibration.png")
    fig_model_selection(table_sel, choice_["references"], choice_, ds, F / "02_model_selection.png")
    fig_algorithms(hist0, table_alg, ds, F / "03_algorithms.png")
    fig_generative(mod0, df_tr[V].values, S, ds, F / "04_generative_validation.png")
    fig_HI_population(feat_tr, ds, F / "05_HI_population.png")
    fig_trajectories(feat_tr, "HI", r"$HI(t)=F(v_t)-F(v_0)$", f"{ds} · Health Indicator per engine (train)",
                     F / "06_HI_engines.png")
    fig_HI_bins(feat_tr, info, ds, F / "07_HI_bins.png")
    fig_decomposition(feat_tr, ds, F / "08_energy_decomposition.png")
    simple_approx, taylor = taylor_HI(mod0, c0["st_tr"], feat_tr, df_tr, S, CFG["REFERENCE_CYCLES"])
    fig_taylor(feat_tr, simple_approx, taylor, ds, F / "09_taylor_approximation.png")
    fig_trajectories(feat_tr, "lambda_min", r"$\lambda_{\min}(H_F)$", f"{ds} · Minimum curvature of the Hessian per engine (train)",
                     F / "10_lambda_min_engines.png", bound=mod0.convexity_bound())
    fig_lambda_population(feat_tr, mod0.convexity_bound(), ds, F / "11_lambda_min_population.png")
    fig_hessian_spectrum(feat_tr, c0["phys_tr"]["eigenvalues"], ds, F / "12_hessian_spectrum.png")
    fig_latent_map(feat_tr, c0["phys_tr"], ds, F / "13_latent_map.png")
    fig_force_field(mod0, df_tr[V].values, c0["st_tr"], feat_tr, ds, F / "14_force_field.png")
    fig_surface(mod0, df_tr[V].values, c0["st_tr"], feat_tr, ds, F / "15_F_surface.png")
    fig_singular_values(mod0, ds, F / "16_singular_values.png")
    fig_unstable_direction(mod0, c0["st_tr"], feat_tr, S, ds, F / "17_unstable_direction.png")
    fig_alarms(instability_alarms(feat_tr), instability_alarms(feat_te), ds, F / "18_instability_criterion.png")
    fig_quality({k: indicator_quality(feat_tr, k) for k in INDICATORS}, ds, F / "19_indicator_quality.png")
    Dv, lab, centres, sil = degradation_signatures(df_tr, S)
    fig_signatures(Dv, lab, centres, sil, S, ds, F / "20_degradation_signatures.png")
    # 21-22: seed-0 hybrid model, refitted with the saved hyperparameters
    params = {k: v for k, v in read_json(out / "04_regressor_hyperparameters.json").items() if k != "fingerprint"}
    r0 = fit_and_evaluate(feat_tr, feat_te, "hybrid", columns_for(c0["groups"], "hybrid"), 0, params["hybrid"])
    fig_test(r0, ds, F / "21_hybrid_test.png")
    fig_test_trajectories(feat_te, r0, ds, F / "22_test_trajectories.png")
    # 23-26: from the saved tables
    p = pd.read_csv(out / "06_test_predictions.csv")
    mean_preds = {c: p[f"pred_{c}"].values for c in CONFIGS}
    fig_error_by_bin(mean_preds, p["RUL_true"].values, ds, F / "23_error_by_bin.png")
    fig_importance(pd.read_csv(out / "08_permutation_importance.csv"), ds, F / "24_permutation_importance.png")
    fig_comparison(mean_preds, p["RUL_true"].values, pd.read_csv(out / "07_statistical_comparison.csv"), ds,
                   F / "25_statistical_comparison.png")
    fig_sensitivity(pd.read_csv(out / "10_sensitivity.csv"), ds, F / "26_sensitivity.png")
    log(f"  {ds}: figures redrawn")
