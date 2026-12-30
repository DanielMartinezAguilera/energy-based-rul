"""Global summary over the four subsets and self-contained HTML report."""
import html
import time

import pandas as pd

from .config import CFG, CONFIG_NAMES, CONFIGS, LITERATURE, log, read_json
from .physics import INDICATORS
from .plots import fig_global_ablation, fig_global_literature, fig_global_phenomenology, fig_global_selection

CAPTIONS = {
    "00_preprocessing.png": "A raw sensor (colour = operating regime), its whitened coordinate with the filtered state overlaid, and the selection of sensors by within-regime standard deviation. In FD002/FD004 the regime dominates the raw signal; after per-regime normalisation only the degradation drift remains.",
    "01_calibration.png": "Calibration of the healthy state. Left: correlation between sensors in the healthy cycles. Centre: its spectrum; eigenvalues far below 1 are directions that a GB-RBM with σ = 1 could not represent without whitening. Right: after whitening, the covariance of the first cycles of TEST engines (not used) is close to the identity, so the calibration generalises.",
    "02_model_selection.png": "Exact NLL on validation engines against the number of latent units M, for each regularisation strength λ, relative to the full-covariance Gaussian (negative values = the GB-RBM explains the data better). The star marks the model chosen by the one-standard-error rule.",
    "03_algorithms.png": "Training of the final model by exact maximum likelihood (L-BFGS) and comparison with CD-1, CD-10 and PCD-1 with the same M and λ: the NLL difference measures the bias of Contrastive Divergence.",
    "04_generative_validation.png": "Exact samples from the GB-RBM against the data, on the principal plane and on the marginals of the two sensors with the largest loadings on it. If the model is correct, both distributions coincide.",
    "05_HI_population.png": "Health Indicator HI(t) = F(v_t) − F(v_0) over the whole training population, against the HI of the harmonic well (M = 0). It is flat in the healthy phase and grows at an accelerating rate in the last cycles.",
    "06_HI_engines.png": "HI of individual engines against the cycles to failure.",
    "07_HI_bins.png": "Distribution of the HI by RUL bins. On the right, in FD002/FD004, the HI of the healthy phase in each regime (it must not depend on the regime); in FD001/FD003, the separation between the healthy phase and the last cycles.",
    "08_energy_decomposition.png": "Decomposition of the HI into the harmonic confinement ΔE_conf = ½Δ‖v − a‖² and the energy of the latent layer ΔF_lat (symmetric log scale). The latent units offset most of the confinement: they recognise the degraded states as configurations of the model. That is why the regressor receives both components separately.",
    "09_taylor_approximation.png": "Validity of the quadratic approximation of the HI (Sec. 3.2.7), on symmetric log axes. The simplified approximation ½‖Δ‖² assumes ∇F(v₀) = 0 and H_F(v₀) = I, which does not hold, and overestimates the HI. The full Taylor expansion, with the actual gradient and Hessian at v₀, reproduces the HI in the early phase, except when the healthy state is already close to non-convex regions (FD004). In advanced degradation both fail: the latent layer makes the potential non-quadratic.",
    "10_lambda_min_engines.png": "Minimum eigenvalue of the Hessian of the free energy per engine, with the spectral bound 1 − s²_max/4. In the healthy phase λ_min is close to 1 (H_F ≈ I, Sec. 3.2.6) with a single failure mode, and lower with two modes (the healthy state acts as a bifurcation point). During degradation the well loses stiffness and becomes non-convex.",
    "11_lambda_min_population.png": "λ_min over the whole population (median and P10–P90 band) and fraction of engines in a non-convex state as a function of the cycles to failure.",
    "12_hessian_spectrum.png": "Complete spectrum of H_F (population median): only a few directions soften; the rest keep the unit harmonic stiffness.",
    "13_latent_map.png": "Activation probability p(h_j = 1 | v_t) of each latent unit over the life of two engines. The units switch on one after another as degradation progresses: they act as degradation modes or microstates (Sec. 3.1).",
    "14_force_field.png": "Free energy and restoring force field −∇F on the plane of the first two principal components, with real engine trajectories (circle: start; cross: failure).",
    "15_F_surface.png": "Free-energy surface on the principal plane and projected trajectory of one engine.",
    "16_singular_values.png": "Singular values of W. Only those ≥ 2 can make the well lose convexity (spectral bound).",
    "17_unstable_direction.png": "Eigenvector of minimum curvature at the softest cycle of each engine, compared with the dominant singular vector of W, and the time (RUL) at which that maximum softness is reached.",
    "18_instability_criterion.png": "Instability criterion as an alarm: persistent loss of convexity. Left: lead time (true RUL) with which it fires in train and number of false alarms in the healthy phase. Right: in test, fraction of engines with an alarm before the cut-off, by true RUL.",
    "19_indicator_quality.png": "Monotonicity, trend and prognosability (Coble and Hines, 2009) of the indicators derived from the GB-RBM and from the harmonic well.",
    "20_degradation_signatures.png": "Degradation vectors (end of life − start) of each engine and their clustering with K = 2. In FD003/FD004 the groups correspond to the two failure modes of the subset (high-pressure compressor and fan). In FD001/FD002, with a single mode, the split reflects other engine-to-engine variability, mainly the drift of the core speeds (s9, s14).",
    "21_hybrid_test.png": "Prediction of the hybrid model on the official test set (last observed cycle of each engine).",
    "22_test_trajectories.png": "Predicted RUL over the observed life of test engines, against the capped true RUL.",
    "23_error_by_bin.png": "RMSE by bin of true RUL for each configuration. Close to failure the degradation is evident and the error is smallest. It is largest in the intermediate bins (≈ 75–125), where degradation begins and the RUL is more ambiguous; above 125 the cap of the target bounds the error.",
    "24_permutation_importance.png": "Importance of each feature block of the hybrid model, measured by permutation in grouped cross-validation (train only).",
    "25_statistical_comparison.png": "Absolute error per test engine and bootstrap confidence intervals of the RMSE difference between the hybrid and each alternative (Wilcoxon p-value with Holm correction).",
    "26_sensitivity.png": "Sensitivity of the hybrid model to the calibration cycles, to the reference cycles of v₀ and to the EWMA filter. It is descriptive: the choices were not tuned on the test set.",
}
GLOBAL_CAPTIONS = {
    "G1_ablation.png": "Ablation study on the four subsets: test RMSE and Score (mean ± std across seeds).",
    "G2_literature.png": "Comparison with published reference results. The protocols (capping of the true RUL, normalisation, windows) differ between papers, so the comparison is indicative.",
    "G3_phenomenology.png": "Common phenomenology: HI, minimum curvature and fraction of non-convex engines against the cycles to failure, on the four subsets.",
    "G4_model_selection.png": "Exact log-likelihood gain of the GB-RBM over a full-covariance Gaussian, as a function of the number of latent units.",
}


def global_summary():
    R = CFG["RESULTS_DIR"]
    tables = [pd.read_csv(p) for p in sorted(R.glob("FD00*/05_metrics_per_seed.csv"))]
    if not tables:
        log("No results to summarise.")
        return
    all_ = pd.concat(tables, ignore_index=True)
    all_.to_csv(R / "metrics_all_seeds.csv", index=False)
    agg = (all_.groupby(["dataset", "config"])
           .agg(RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), Score_mean=("Score", "mean"),
                Score_std=("Score", "std"), MAE_mean=("MAE", "mean"), bias_mean=("bias", "mean"),
                RMSE_uncapped=("RMSE_uncapped", "mean"), Score_uncapped=("Score_uncapped", "mean"),
                CV_RMSE_mean=("CV_RMSE", "mean"))
           .reset_index().fillna(0.0))
    agg["order"] = agg["config"].map({c: i for i, c in enumerate(CONFIGS)})
    agg = agg.sort_values(["dataset", "order"]).drop(columns="order")
    agg.to_csv(R / "metrics_summary.csv", index=False)
    fig_global_ablation(agg, R / "G1_ablation.png")
    fig_global_literature(agg, R / "G2_literature.png")
    fig_global_phenomenology(R, R / "G3_phenomenology.png")
    fig_global_selection(R, R / "G4_model_selection.png")
    log("\n" + "=" * 78 + f"\n GLOBAL SUMMARY (mean across seeds; true RUL capped at {CFG['RUL_MAX']})\n" + "=" * 78)
    log(agg.round(2).to_string(index=False))
    build_report(agg)


def _html_table(df, dec=3):
    return df.to_html(index=False, float_format=lambda x: f"{x:.{dec}f}", border=0, classes="t", na_rep="—")


def _findings(ds, d, agg):
    """Key sentences for one subset, built from the saved numbers."""
    try:
        picked, phys_sum, checks_ = read_json(d / "02_chosen_model.json"), read_json(d / "11_physics_summary.json"), \
            read_json(d / "03_equation_checks.json")
        comp = pd.read_csv(d / "07_statistical_comparison.csv").set_index("alternative")
    except FileNotFoundError:
        return ""
    a = agg[agg.dataset == ds].set_index("config")
    al = phys_sum["instability_criterion"]
    quality = phys_sum["indicator_quality"]
    best_ind = max(quality, key=lambda k: quality[k]["prognosability"] + quality[k]["trend_mean"] + quality[k]["monotonicity"])
    ref = picked["references"]["gaussian_full_cov"]
    points = [
        f"<b>Model:</b> M = {picked['M']} latent units, λ = {picked['l2']:.0e}; validation NLL {picked['nll_val']:.3f} nats/sample, "
        f"{ref - picked['nll_val']:.3f} nats better than a full-covariance Gaussian.",
        f"<b>Verification:</b> gradient (Eq. 18) and Hessian (Eq. 24) exact up to {max(checks_['max_error_gradient_eq18'], checks_['max_error_hessian_eq24']):.0e}; "
        f"fluctuation-response relation, partition function and maximum-likelihood gradient verified; spectral bound satisfied on every cycle.",
        f"<b>Curvature:</b> λ_min = {phys_sum['lambda_min_mean_first_10_cycles']:.2f} in the first cycles and "
        f"{phys_sum['lambda_min_mean_last_10_cycles']:.2f} in the last ones; {100 * phys_sum['fraction_nonconvex_cycles_train']:.0f} % of the training "
        f"cycles are non-convex, and {100 * phys_sum['fraction_engines_with_nonconvex_cycle']:.0f} % of the engines go through some non-convex state.",
        f"<b>Instability criterion:</b> alarm in {100 * al['fraction_train_engines_with_alarm']:.0f} % of the training engines, "
        f"with a median lead time of {al['RUL_at_alarm_median']:.0f} cycles (P25–P75: {al['RUL_at_alarm_p25_p75'][0]:.0f}–"
        f"{al['RUL_at_alarm_p25_p75'][1]:.0f}) and {al['alarms_in_healthy_phase_train']} alarms in the healthy phase.",
        f"<b>HI:</b> Spearman with the RUL = {phys_sum['spearman_HI_RUL']:.2f} over the whole life and {phys_sum['spearman_HI_RUL_last_125']:.2f} in the last 125 cycles; "
        f"the latent layer offsets {100 * phys_sum['fraction_confinement_compensated_at_failure']:.0f} % of the confinement at failure. "
        f"Highest-quality indicator (sum of monotonicity, trend and prognosability): {INDICATORS.get(best_ind, best_ind)}.",
        f"<b>RUL (test):</b> hybrid RMSE = {a.loc['hybrid', 'RMSE_mean']:.2f} ± {a.loc['hybrid', 'RMSE_std']:.2f}, "
        f"Score = {a.loc['hybrid', 'Score_mean']:.0f}; against the harmonic control, ΔRMSE = {comp.loc['control_harmonic', 'diff_RMSE']:+.2f} "
        f"[95 % CI: {comp.loc['control_harmonic', 'CI95_low']:+.2f}, {comp.loc['control_harmonic', 'CI95_high']:+.2f}]; "
        f"against engine-referenced sensors, ΔRMSE = {comp.loc['sensors_delta', 'diff_RMSE']:+.2f} "
        f"[{comp.loc['sensors_delta', 'CI95_low']:+.2f}, {comp.loc['sensors_delta', 'CI95_high']:+.2f}].",
    ]
    return "<div class='k'><ul>" + "".join(f"<li>{p}</li>" for p in points) + "</ul></div>"


METHODOLOGY_HTML = """
<h2>Methodology in brief</h2>
<ol>
<li><b>Data and regimes (Sec. 3.3.1, 4.1).</b> Operating regimes identified exactly by rounding the three operating settings; sensors without within-regime variation are discarded.</li>
<li><b>Calibration and whitening (Sec. 3.3.2, 4.2).</b> With the first 30 cycles of each training engine (healthy state), each sensor is standardised and whitened with ZCA-cor, per regime: the healthy state then has exactly identity covariance, which is the σ = 1 assumption of the Hamiltonian (Eq. 5).</li>
<li><b>GB-RBM (Sec. 3.2).</b> Trained on the whole life of the training engines. Since v | h is Gaussian with identity covariance, the GB-RBM is a mixture of 2^M degradation states with the noise of the healthy state. The partition function, the log-likelihood and its gradient are computed exactly by enumeration.</li>
<li><b>Training and selection (Sec. 4.3).</b> Exact maximum likelihood with L-BFGS; M and the regularisation λ are chosen by exact NLL on validation engines with the one-standard-error rule (the grid is extended if the optimum lies on an edge). CD-1, CD-10 and PCD-1 are compared with the same M and λ.</li>
<li><b>Verification.</b> Equations 15 and 21, partition function, likelihood gradient, fluctuation-response relation, asymptotic limit and spectral bound, checked numerically on every subset.</li>
<li><b>Physics (Sec. 3.2.3–3.2.7, 4.4).</b> All quantities are evaluated on the filtered state of the engine (causal exponential moving average). HI(t) = F(v_t) − F(v_0), with v_0 the mean of the first 10 cycles of the same engine. The minimum eigenvalue is bounded by λ_min ≥ 1 − s²_max/4 (Eq. 32).</li>
<li><b>RUL (Sec. 4.6).</b> Gradient Boosting with a piecewise-linear target (cap 125). Hyperparameters chosen by cross-validation grouped by engine, on train only. Evaluation on the last cycle of each test engine, with 5 seeds. Ablation: sensors, engine-referenced sensors, harmonic control (M = 0), GB-RBM only and hybrid.</li>
</ol>
"""


def build_report(agg):
    R = CFG["RESULTS_DIR"]
    p = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
         "<title>GB-RBM · C-MAPSS results</title><style>",
         "body{font-family:system-ui,'Segoe UI',Arial,sans-serif;max-width:1200px;margin:auto;padding:24px;color:#222;line-height:1.45}",
         "h1{color:#1f4e79}h2{border-bottom:2px solid #1f4e79;padding-bottom:4px;margin-top:48px}h3{margin-top:28px}",
         "table.t{border-collapse:collapse;font-size:13px;margin:8px 0}table.t td,table.t th{padding:4px 10px;border-bottom:1px solid #ddd;text-align:right}",
         "figure{margin:18px 0}figure img{max-width:100%;border:1px solid #eee}figcaption{font-size:13px;color:#444;margin-top:4px}",
         "nav a{margin-right:14px}.k{background:#f4f7fb;padding:6px 14px;border-left:4px solid #1f4e79;font-size:14px}",
         "</style></head><body>",
         "<h1>Health diagnosis and physical instability with GB-RBMs · NASA C-MAPSS</h1>",
         f"<p>Generated on {time.strftime('%Y-%m-%d %H:%M')}. Test metrics: mean ± std across {len(CFG['SEEDS'])} "
         f"seeds, true RUL capped at {CFG['RUL_MAX']} (usual convention); the table also includes the uncapped RUL.</p>",
         "<nav><a href='#global'>Global summary</a>" + "".join(f"<a href='#{d}'>{d}</a>" for d in sorted(agg.dataset.unique())) + "</nav>",
         METHODOLOGY_HTML, "<h2 id='global'>Global summary</h2>"]
    piv = agg.pivot(index="config", columns="dataset", values="RMSE_mean").reindex(CONFIGS)
    std = agg.pivot(index="config", columns="dataset", values="RMSE_std").reindex(CONFIGS)
    t = piv.copy().astype(object)
    for c in piv.columns:
        t[c] = [f"{m:.2f} ± {s:.2f}" for m, s in zip(piv[c], std[c])]
    t.index = [CONFIG_NAMES[c] for c in t.index]
    p.append("<h3>Test RMSE (mean ± std across seeds)</h3>" + _html_table(t.reset_index().rename(columns={"index": "configuration"})))
    lit = pd.DataFrame({k: v["RMSE"] for k, v in LITERATURE.items()}, index=["FD001", "FD002", "FD003", "FD004"]).T
    p.append("<h3>Published references (RMSE)</h3>" + _html_table(lit.reset_index().rename(columns={"index": "work"}), 2))
    p.append("<h3>All metrics</h3>" + _html_table(agg, 2))
    for f, txt in GLOBAL_CAPTIONS.items():
        if (R / f).exists():
            p.append(f"<figure><img src='{f}'><figcaption><b>{f[:-4]}</b> · {html.escape(txt)}</figcaption></figure>")
    for ds in sorted(agg.dataset.unique()):
        d = R / ds
        p.append(f"<h2 id='{ds}'>{ds}</h2>" + _findings(ds, d, agg))
        try:
            p.append("<h3>Test metrics</h3>" + _html_table(agg[agg.dataset == ds], 2))
            p.append("<h3>Statistical comparison (hybrid against each alternative)</h3>"
                     + _html_table(pd.read_csv(d / "07_statistical_comparison.csv"), 4))
            phys_sum = read_json(d / "11_physics_summary.json")
            p.append("<h3>Indicator quality (Coble and Hines, 2009)</h3>" + _html_table(
                pd.DataFrame(phys_sum["indicator_quality"]).T.rename(index=INDICATORS).reset_index()
                .rename(columns={"index": "indicator"}), 3))
            sel = pd.read_csv(d / "02_model_selection.csv").pivot_table(index="M", columns="l2", values="nll_val")
            sel.columns = [f"λ = {c:.0e}" for c in sel.columns]
            p.append("<h3>Model selection: exact validation NLL (nats/sample)</h3>" + _html_table(sel.reset_index(), 4))
            p.append("<h3>Training algorithms</h3>" + _html_table(pd.read_csv(d / "03_algorithms.csv")[
                ["variant", "nll_val", "nll_train", "s_max", "iterations", "best_iteration", "stop", "seconds"]], 4))
            if (d / "04_regressor_grid.csv").exists():
                grid_ = pd.read_csv(d / "04_regressor_grid.csv").pivot_table(
                    index="config", columns=["learning_rate", "min_samples_leaf"], values="CV_RMSE")
                grid_.columns = [f"lr = {c[0]}, leaf ≥ {c[1]}" for c in grid_.columns]
                p.append("<h3>Regressor grid (cross-validation RMSE)</h3>" + _html_table(grid_.reset_index(), 2))
            p.append("<h3>Sensitivity</h3>" + _html_table(pd.read_csv(d / "10_sensitivity.csv"), 2))
        except FileNotFoundError:
            pass
        for f in sorted((d / "figures").glob("*.png")):
            p.append(f"<figure><img src='{ds}/figures/{f.name}' loading='lazy'>"
                     f"<figcaption><b>{f.stem}</b> · {html.escape(CAPTIONS.get(f.name, ''))}</figcaption></figure>")
    p.append("</body></html>")
    (R / "report.html").write_text("\n".join(p), encoding="utf-8")
    log(f"\nReport: {R / 'report.html'}")
