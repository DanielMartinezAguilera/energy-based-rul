"""Figures (300 dpi). Each function draws one figure of the thesis or of the HTML report."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from .config import BLUE, CFG, CONFIG_COLORS, CONFIG_NAMES, CONFIGS, GREEN, GREY, LITERATURE, ORANGE, RED, read_json
from .data import columns_v, columns_z
from .physics import INDICATORS, initial_state
from .regression import target

# Display labels of the feature blocks in the permutation-importance figure
_BLOCK_LABELS = {"latent_dist": "latent distance", "latent_var": "latent variance", "grad_norm": "gradient norm",
                 "rec_error": "reconstruction error", "HI_slope": "HI slope"}


def _block_labels(series):
    return [_BLOCK_LABELS.get(str(v), str(v)) for v in series]


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=CFG["DPI"])
    plt.close(fig)


def sample_engines(ids, n, seed=0):
    ids = np.sort(np.unique(ids))
    return np.sort(np.random.default_rng(seed).choice(ids, min(n, len(ids)), replace=False))


def _boxes(ax, data, labels_list, colours=None, rot=0):
    bp = ax.boxplot(data, showfliers=False, patch_artist=True)
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor(colours[i] if colours else "#d6e4f0")
        b.set_alpha(0.7)
    ax.set_xticks(np.arange(1, len(labels_list) + 1))
    ax.set_xticklabels(labels_list, rotation=rot, ha="right" if rot else "center")


def _band(ax, var, col, color, label_, rul_max=300, log=False):
    """Median and P10-P90 band of a quantity against the cycles to failure."""
    d = var[var["RUL"] <= rul_max]
    q = d.groupby("RUL")[col].quantile([0.1, 0.5, 0.9]).unstack()
    if log:
        q = q.clip(lower=1e-3)
    ax.fill_between(-q.index, q[0.1], q[0.9], color=color, alpha=0.18)
    ax.plot(-q.index, q[0.5], color=color, lw=1.6, label=label_)
    if log:
        ax.set_yscale("log")


def fig_preprocessing(df_tr, S, info, ds, path):
    s = "s11" if "s11" in S else S[0]
    m = sample_engines(df_tr.engine, 1, 7)[0]
    e = df_tr[df_tr["engine"] == m]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
    ax[0].scatter(e["cycle"], e[s], c=e["regime"], cmap="tab10", s=8, vmin=0, vmax=9)
    ax[0].set(title=f"Engine {m}: raw {s} (colour = regime)", xlabel="Cycle", ylabel=s)
    ax[1].scatter(e["cycle"], e[f"v_{s}"], c=e["regime"], cmap="tab10", s=8, vmin=0, vmax=9)
    ax[1].plot(e["cycle"], e[f"v_{s}"].ewm(span=CFG["SPAN_EWMA"]).mean(), color="k", lw=1.2,
               label="filtered state (EWMA)")
    ax[1].axvspan(0, info["healthy_cycles"], color=GREEN, alpha=0.12, label="calibration (healthy cycles)")
    ax[1].set(title=f"Whitened coordinate v_{s} (per-regime ZCA-cor)", xlabel="Cycle", ylabel="v")
    ax[1].legend(frameon=False, fontsize=8)
    std = pd.Series(info["std_within_regime"])
    ax[2].bar(std.index, std.values, color=[BLUE if k in S else GREY for k in std.index])
    ax[2].axhline(CFG["TOL_STD_SENSOR"], color=RED, ls="--", lw=1, label=f"threshold {CFG['TOL_STD_SENSOR']}")
    ax[2].set_yscale("symlog", linthresh=1e-3)
    ax[2].set(title="Within-regime standard deviation (grey = discarded)", ylabel="std (sensor units)")
    ax[2].tick_params(axis="x", rotation=90)
    ax[2].legend(frameon=False)
    fig.suptitle(f"{ds} · Preprocessing ({info['n_regimes']} regime(s), D = {len(S)} sensors)")
    save_fig(fig, path)


def fig_calibration(df_tr, S, healthy, info, ds, path):
    Z, V = columns_z(S), columns_v(S)
    r0 = max(info["normalisation"], key=lambda r: info["normalisation"][r]["n_healthy_samples"])
    msk = healthy & (df_tr["regime"] == int(r0)).values
    R = np.corrcoef(df_tr.loc[msk, Z].values, rowvar=False)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    im = ax[0].imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    ax[0].set_xticks(range(len(S)))
    ax[0].set_xticklabels(S, rotation=90)
    ax[0].set_yticks(range(len(S)))
    ax[0].set_yticklabels(S)
    ax[0].grid(False)
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    ax[0].set_title(f"Sensor correlation in the healthy state (regime {r0})")
    for r, st in info["normalisation"].items():
        ev = np.sort(st["healthy_correlation_eigenvalues"])[::-1]
        ax[1].semilogy(np.arange(1, len(ev) + 1), ev, "o-", ms=3, lw=1, label=f"regime {r}" if info["n_regimes"] > 1 else None)
    ax[1].axhline(1, color=RED, ls="--", lw=1, label="variance 1 (hypothesis σ = 1)")
    ax[1].set(xlabel="Component", ylabel="Eigenvalue (variance)",
              title="Spectrum of the healthy correlation: directions with variance ≪ 1")
    ax[1].legend(frameon=False, fontsize=7)
    ev_te = np.sort(info["whitened_cov_eigenvalues_test_start"])[::-1]
    ax[2].bar(np.arange(1, len(ev_te) + 1), ev_te, color=BLUE)
    ax[2].axhline(1, color=RED, ls="--", lw=1)
    ax[2].set(xlabel="Component", ylabel="Eigenvalue",
              title=f"Whitened covariance over the first {info['healthy_cycles']} TEST cycles")
    fig.suptitle(f"{ds} · Healthy-state calibration and validation of the whitening on unseen engines")
    save_fig(fig, path)


def fig_model_selection(table, refs, chosen, ds, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    base = refs["gaussian_full_cov"]
    cmap = plt.get_cmap("viridis")
    l2s = sorted(table["l2"].unique())
    for i, l2 in enumerate(l2s):
        g = table[table["l2"] == l2].sort_values("M")
        c = cmap(i / max(len(l2s) - 1, 1))
        ax[0].plot(g["M"], g["nll_val"] - base, "o-", color=c, ms=4, label=f"λ = {l2:.0e}")
        ax[1].plot(g["M"], g["s_max"], "o-", color=c, ms=4, label=f"λ = {l2:.0e}")
    ax[0].axhline(0, color="k", ls="--", lw=1, label="full-covariance Gaussian")
    ax[0].plot(chosen["M"], chosen["nll_val"] - base, "*", color=RED, ms=16, label="chosen (1-SE rule)")
    lo = (table["nll_val"] - base).min()
    ax[0].set_ylim(lo - 0.05, max(0.4, lo + 0.6))
    ax[0].set(xlabel="Latent units M", ylabel="NLL val − NLL Gaussian (nats/sample)",
              title="EXACT log-likelihood on validation engines")
    ax[0].legend(frameon=False, fontsize=7, ncol=2)
    ax[1].axhline(2, color=RED, ls="--", lw=1, label=r"$s_{\max}=2$")
    ax[1].set(xlabel="Latent units M", ylabel=r"$s_{\max}(W)$", title="Maximum singular value of the model")
    ax[1].legend(frameon=False, fontsize=7, ncol=2)
    for a in ax:
        a.set_xticks(sorted(int(m) for m in table["M"].unique()))
    fig.suptitle(f"{ds} · Model selection: M = {int(chosen['M'])}, λ = {chosen['l2']:.0e}")
    save_fig(fig, path)


def fig_algorithms(hist_ml, table_alg, ds, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(hist_ml["iteration"], hist_ml["nll_train"], color=BLUE, label="train")
    ax[0].plot(hist_ml["iteration"], hist_ml["nll_val"], color=RED, ls="--", label="validation")
    lo = min(hist_ml["nll_train"].min(), hist_ml["nll_val"].min())
    ax[0].set_ylim(lo - 0.1, lo + 2.5)
    ax[0].set(xlabel="L-BFGS iteration", ylabel="Exact NLL (nats/sample)",
              title="Exact maximum likelihood (final model, seed 0)")
    ax[0].legend(frameon=False)
    ref = float(table_alg.loc[table_alg["variant"].str.startswith("Exact ML"), "nll_val"].iloc[0])
    cols = [BLUE if v.startswith("Exact ML") else ORANGE for v in table_alg["variant"]]
    diff_ = table_alg["nll_val"] - ref
    ax[1].bar(list(table_alg["variant"]), diff_, color=cols)
    for i, d_ in enumerate(diff_):
        ax[1].text(i, d_, f"{d_:+.3f}", ha="center", va="bottom", fontsize=8)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(ylabel="NLL val − NLL val (exact ML)", title="Bias of Contrastive Divergence")
    ax[2].bar(list(table_alg["variant"]), table_alg["s_max"], color=cols)
    ax[2].axhline(2, color=RED, ls="--", lw=1)
    ax[2].set(ylabel=r"$s_{\max}(W)$", title="Maximum singular value by algorithm")
    for a in ax[1:]:
        a.tick_params(axis="x", rotation=15)
    fig.suptitle(f"{ds} · Training algorithms with the same M and λ")
    save_fig(fig, path)


def fig_generative(mod, X, S, ds, path, n=20000):
    rng = np.random.default_rng(0)
    Xd = X[rng.choice(len(X), min(n, len(X)), replace=False)]
    Xm, _ = mod.sample(len(Xd), rng)
    pca = PCA(2).fit(X)
    Zd, Zm = pca.transform(Xd), pca.transform(Xm)
    lim = np.percentile(np.vstack([Zd, Zm]), [0.5, 99.5], axis=0)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for a, Zp, t in [(ax[0], Zd, "Data (complete life, train)"), (ax[1], Zm, "Exact samples from the GB-RBM")]:
        a.hexbin(Zp[:, 0], Zp[:, 1], gridsize=60, bins="log", cmap="viridis",
                 extent=(lim[0, 0], lim[1, 0], lim[0, 1], lim[1, 1]))
        a.set(xlabel="PC1", ylabel="PC2", title=t)
        a.grid(False)
    j1 = int(np.argmax(np.abs(pca.components_[0])))
    c2 = np.abs(pca.components_[1]).copy()
    c2[j1] = -1                                         # two different sensors
    for a, s in zip(ax[2:], [S[j1], S[int(np.argmax(c2))]]):
        j = S.index(s)
        bins = np.linspace(*np.percentile(np.r_[Xd[:, j], Xm[:, j]], [0.2, 99.8]), 60)
        a.hist(Xd[:, j], bins=bins, density=True, alpha=0.5, color=BLUE, label="data")
        a.hist(Xm[:, j], bins=bins, density=True, histtype="step", color=RED, lw=1.5, label="GB-RBM")
        a.set(xlabel=f"v_{s}", ylabel="density", title=f"Marginal of v_{s}")
        a.legend(frameon=False)
    fig.suptitle(f"{ds} · Generative validation: the GB-RBM reproduces the distribution of states")
    save_fig(fig, path)


def fig_HI_population(var, ds, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    _band(ax[0], var, "HI", BLUE, r"$HI=F(v_t)-F(v_0)$ (GB-RBM)")
    _band(ax[0], var, "HI_arm", GREY, r"$HI_{arm}$ (harmonic well, M = 0)")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set(xlabel="Cycles to failure", ylabel="HI (nats)", title="Median and P10–P90 band (train)")
    ax[0].legend(frameon=False)
    _band(ax[1], var, "HI", BLUE, "HI (GB-RBM)", log=True)
    ax[1].set(xlabel="Cycles to failure", ylabel="HI (log scale)",
              title="Logarithmic scale: accelerated growth near failure")
    fig.suptitle(f"{ds} · Thermodynamic Health Indicator (Eq. 35)")
    save_fig(fig, path)


def fig_trajectories(var, col, ylabel, title_, path, bound=None, n=10):
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for m in sample_engines(var.engine, n):
        e = var[var["engine"] == m]
        ax.plot(-e["RUL"], e[col], lw=1, alpha=0.85)
    if bound is not None:
        ax.axhline(0, color="k", lw=0.8, label=r"$\lambda_{\min}=0$ (loss of convexity)")
        if bound >= var[col].quantile(0.001) - 0.5:
            ax.axhline(bound, color=RED, ls="--", lw=1, label=rf"bound $1-s_{{\max}}^2/4={bound:+.3f}$")
        else:
            ax.plot([], [], color=RED, ls="--", lw=1, label=rf"bound $1-s_{{\max}}^2/4={bound:+.2f}$ (off axis)")
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set(xlabel="Cycles to failure", ylabel=ylabel, title=title_)
    save_fig(fig, path)


def fig_HI_bins(var, info, ds, path):
    bins = [0, 25, 50, 75, 100, 150, 1000]
    lab = ["0–25", "25–50", "50–75", "75–100", "100–150", "≥150"]
    t = pd.cut(var["RUL"], bins, right=False, labels=lab)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    _boxes(ax[0], [var.loc[t == e, "HI"].values for e in lab[::-1]], lab[::-1])
    ax[0].set(xlabel="RUL (cycles)", ylabel="HI", title="Distribution of the HI by RUL bins (train)")
    healthy = (var.groupby("engine").cumcount() < info["healthy_cycles"]).values
    if info["n_regimes"] > 1:
        regs = sorted(var["regime"].unique())
        _boxes(ax[1], [var.loc[healthy & (var.regime == r).values, "HI"].values for r in regs], [str(r) for r in regs])
        ax[1].set(xlabel="Operating regime", ylabel="HI",
                  title="HI in the healthy phase by regime: must not depend on the regime")
    else:
        end = (var["RUL"] < 10).values
        ax[1].hist(var.loc[healthy, "HI"], bins=50, alpha=0.6, density=True, label="healthy phase", color=GREEN)
        ax[1].hist(var.loc[end, "HI"], bins=50, alpha=0.6, density=True, label="last 10 cycles", color=RED)
        ax[1].set(xlabel="HI", ylabel="density", title="Separation between the healthy phase and failure")
        ax[1].legend(frameon=False)
    fig.suptitle(f"{ds} · Behaviour of the HI")
    save_fig(fig, path)


def fig_decomposition(var, ds, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    _band(ax[0], var, "HI_conf", ORANGE, r"$\Delta E_{conf}$ (harmonic confinement)")
    _band(ax[0], var, "HI_lat", GREEN, r"$\Delta F_{lat}$ (latent layer)")
    _band(ax[0], var, "HI", BLUE, r"$HI=\Delta E_{conf}+\Delta F_{lat}$")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_yscale("symlog", linthresh=1)
    ax[0].set(xlabel="Cycles to failure", ylabel="nats (symmetric log scale)",
              title="Decomposition of the HI (median and P10–P90)")
    ax[0].legend(frameon=False, fontsize=8)
    d = var[var["RUL"] <= 300]
    med = d.groupby("RUL")[["HI_conf", "HI_lat"]].median()
    frac = (-med["HI_lat"] / med["HI_conf"].where(med["HI_conf"].abs() > 0.5))
    ax[1].plot(-frac.index, frac.values, color=GREEN)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set(xlabel="Cycles to failure", ylabel=r"$-\Delta F_{lat}/\Delta E_{conf}$",
              title="Fraction of the confinement compensated by the latent layer")
    fig.suptitle(f"{ds} · Free energy = harmonic confinement + latent energy")
    save_fig(fig, path)


def taylor_HI(mod, st, var, df, S, n0):
    """Quadratic approximations of the HI (Sec. 3.2.7) for each (engine, cycle):
       simplified:        HI ≈ 1/2 ||Δ||^2                    (assumes ∇F(v0) = 0 and H_F(v0) = I)
       full Taylor:       HI ≈ ∇F(v0)^T Δ + 1/2 Δ^T H_F(v0) Δ   (Eq. 38, with the actual values at v0)"""
    v0 = initial_state(df, S, n0)
    g0 = pd.DataFrame(mod.gradient_F(v0.values), index=v0.index)
    H0 = mod.hessian(v0.values)
    pos = {m: i for i, m in enumerate(v0.index)}
    i = var["engine"].map(pos).values
    Dl = st - v0.values[i]
    simple_approx = 0.5 * np.sum(Dl ** 2, axis=1)
    taylor = np.sum(g0.values[i] * Dl, axis=1) + 0.5 * np.einsum("nd,nde,ne->n", Dl, H0[i], Dl)
    return simple_approx, taylor


def fig_taylor(var, simple_approx, taylor, ds, path):
    rng = np.random.default_rng(0)
    idx = rng.choice(len(var), min(15000, len(var)), replace=False)
    y = var["HI"].values
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    early = var["RUL"].values > 100
    r2 = lambda a, b: 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)
    for a, x, t in [(ax[0], simple_approx, r"simplified: $\frac{1}{2}\|v_t-v_0\|^2$"),
                    (ax[1], taylor, r"Taylor (Eq. 38): $\nabla F(v_0)^T\Delta+\frac{1}{2}\Delta^T H_F(v_0)\Delta$")]:
        sc = a.scatter(x[idx], y[idx], c=np.minimum(var["RUL"].values[idx], 150), s=3, cmap="viridis_r", alpha=0.6)
        lim = np.percentile(np.r_[x[idx], y[idx]], [0.2, 99.8])
        a.plot(lim, lim, color=RED, lw=1, label="equality")
        a.set_xscale("symlog", linthresh=1)
        a.set_yscale("symlog", linthresh=1)
        a.set(xlim=lim, ylim=lim, xlabel=t, ylabel="exact HI",
              title=f"R² in the early phase (RUL > 100) = {r2(y[early], x[early]):.3f}")
        a.legend(frameon=False, loc="upper left")
    fig.colorbar(sc, ax=ax, label="RUL (capped at 150)", fraction=0.03)
    fig.suptitle(f"{ds} · Validity of the quadratic approximation of the HI (Sec. 3.2.7)")
    fig.savefig(path, dpi=CFG["DPI"])
    plt.close(fig)


def fig_lambda_population(var, bound, ds, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    _band(ax[0], var, "lambda_min", BLUE, r"$\lambda_{\min}(H_F)$")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].axhline(1, color=GREY, ls=":", lw=1, label="harmonic stiffness (H_F = I)")
    ax[0].set(xlabel="Cycles to failure", ylabel=r"$\lambda_{\min}$",
              title=f"Median and P10–P90 (spectral bound: {bound:+.2f})")
    ax[0].legend(frameon=False, fontsize=8)
    d = var[var["RUL"] <= 300]
    f = d.groupby("RUL")["lambda_min"].apply(lambda s: (s <= 0).mean())
    ax[1].plot(-f.index, f.values, color=RED)
    ax[1].set(xlabel="Cycles to failure", ylabel="fraction of engines",
              title=r"Fraction of engines in a non-convex state ($\lambda_{\min}\leq 0$)", ylim=(0, 1))
    fig.suptitle(f"{ds} · Minimum curvature of the free energy in the population")
    save_fig(fig, path)


def fig_hessian_spectrum(var, eigvals, ds, path):
    d = pd.DataFrame(eigvals, columns=[f"l{i + 1}" for i in range(eigvals.shape[1])])
    d["RUL"] = var["RUL"].values
    med = d[d["RUL"] <= 300].groupby("RUL").median()
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    cmap = plt.get_cmap("viridis")
    for i, c in enumerate(med.columns):
        ax.plot(-med.index, med[c].rolling(5, min_periods=1).mean(), color=cmap(i / max(len(med.columns) - 1, 1)),
                lw=1.2, label=rf"$\lambda_{{{i + 1}}}$" if i in (0, 1, 2, len(med.columns) - 1) else None)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="Cycles to failure", ylabel="eigenvalue (population median)",
           title=f"{ds} · Complete spectrum of the Hessian $H_F$ over the life")
    ax.legend(frameon=False, fontsize=8, ncol=4)
    save_fig(fig, path)


def fig_latent_map(var, phys, ds, path):
    """Activation probability p(h_j = 1 | v_t) of each latent unit over the life of two
    engines: the units are sorted by the mean time at which they switch on."""
    ph = phys["p_h"]
    weight = ph * (-var["RUL"].values[:, None])
    order = np.argsort(weight.sum(0) / np.maximum(ph.sum(0), 1e-9))
    eng = sample_engines(var.engine, 2, 11)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    for a, m in zip(ax, eng):
        msk = (var["engine"] == m).values
        im = a.imshow(ph[msk][:, order].T, aspect="auto", cmap="magma", vmin=0, vmax=1,
                      extent=(-var["RUL"].values[msk].max() - 0.5, 0.5, ph.shape[1] - 0.5, -0.5))
        a.set(xlabel="Cycles to failure", ylabel="latent unit (ordered)", title=f"Engine {m}")
        a.set_yticks(np.arange(0, ph.shape[1], max(1, ph.shape[1] // 10)))
        a.grid(False)
    fig.colorbar(im, ax=ax, label=r"$p(h_j=1\,|\,v_t)$", fraction=0.025)
    fig.suptitle(f"{ds} · Latent states over the life: the units act as degradation modes")
    fig.savefig(path, dpi=CFG["DPI"])
    plt.close(fig)


def _pca_plane(X, n):
    pca = PCA(2).fit(X)
    Z = pca.transform(X)
    lo, hi = np.percentile(Z, 0.5, axis=0), np.percentile(Z, 99.5, axis=0)
    pad = 0.15 * (hi - lo)
    g1, g2 = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], n), np.linspace(lo[1] - pad[1], hi[1] + pad[1], n))
    return pca, g1, g2, pca.inverse_transform(np.c_[g1.ravel(), g2.ravel()])


def fig_force_field(mod, X, st, var, ds, path):
    """F and -∇F on the plane of the first two principal components (2D slice of R^D:
    F is evaluated at points of the plane and the gradient is projected onto it)."""
    pca, g1, g2, V = _pca_plane(X, 40)
    Fg = mod.free_energy(V).reshape(g1.shape)
    G = mod.gradient_F(V) @ pca.components_.T
    fig, ax = plt.subplots(figsize=(7.8, 6))
    cf = ax.contourf(g1, g2, Fg, levels=30, cmap="viridis")
    fig.colorbar(cf, ax=ax, label=r"$F(v)$")
    s = 2
    ax.quiver(g1[::s, ::s], g2[::s, ::s], -G[:, 0].reshape(g1.shape)[::s, ::s], -G[:, 1].reshape(g1.shape)[::s, ::s],
              color="white", alpha=0.7, width=0.003)
    for m in sample_engines(var.engine, 4, 3):
        z = pca.transform(st[(var["engine"] == m).values])
        ax.plot(z[:, 0], z[:, 1], color=RED, lw=1.2)
        ax.plot(z[0, 0], z[0, 1], "o", color="white", ms=4)
        ax.plot(z[-1, 0], z[-1, 1], "x", color=RED, ms=7)
    var_ratio = pca.explained_variance_ratio_ * 100
    ax.set(xlabel=f"PC1 ({var_ratio[0]:.0f} % var.)", ylabel=f"PC2 ({var_ratio[1]:.0f} % var.)",
           title=f"{ds} · Restoring force field $-\\nabla_v F$ (o: start, x: failure)")
    ax.grid(False)
    save_fig(fig, path)


def fig_surface(mod, X, st, var, ds, path):
    pca, g1, g2, V = _pca_plane(X, 50)
    Fg = mod.free_energy(V).reshape(g1.shape)
    m = sample_engines(var.engine, 1, 5)[0]
    z = pca.transform(st[(var["engine"] == m).values])
    fz = mod.free_energy(pca.inverse_transform(z))
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(g1, g2, Fg, cmap="viridis", alpha=0.6, linewidth=0)
    ax.plot(z[:, 0], z[:, 1], fz + 0.01 * np.ptp(Fg), color=RED, lw=2.5, label=f"Engine {m} (projection)")
    ax.view_init(elev=28, azim=-60)
    ax.set(xlabel="PC1", ylabel="PC2", zlabel=r"$F(v)$", title=f"{ds} · Free-energy surface in the principal plane")
    ax.legend()
    save_fig(fig, path)


def fig_singular_values(mod, ds, path):
    s = mod.singular_values()
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    ax.bar(np.arange(1, len(s) + 1), s, color=[RED if x >= 2 else BLUE for x in s])
    ax.axhline(2, color=RED, ls="--", lw=1, label=r"$s=2$: threshold for $\lambda_{\min}\leq 0$ to be possible")
    ax.set(xlabel="Index m", ylabel=r"$s_m$", title=rf"{ds} · Singular values of $W$ (red: $s_m\geq 2$)")
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, path)


def fig_unstable_direction(mod, st, var, S, ds, path):
    """Eigenvector of minimum curvature at the cycle of lowest lambda_min of each engine,
    compared with the dominant singular vector p1 of W."""
    rows = var.groupby("engine")["lambda_min"].idxmin().values
    _, vecs = np.linalg.eigh(mod.hessian(st[rows]))
    u = vecs[:, :, 0]
    p1 = np.linalg.svd(mod.W)[0][:, 0]
    p1 = p1 * np.sign(p1.sum())
    u = u * np.sign(u @ p1)[:, None]
    cosine = np.abs(u @ p1)
    rul_min = var.loc[rows, "RUL"].values
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4))
    x = np.arange(len(S))
    ax[0].bar(x - 0.2, u.mean(0), 0.4, yerr=u.std(0), color=BLUE, capsize=2, label="eigenvector of λ_min")
    ax[0].bar(x + 0.2, p1, 0.4, color=GREY, label=r"singular vector $p_1$ of $W$")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"v_{s}" for s in S], rotation=45)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set(ylabel="component (ZCA-cor coordinates)",
              title=f"Direction of minimum stiffness (mean |cos| with $p_1$ = {cosine.mean():.2f})")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].hist(rul_min, bins=20, color=BLUE, alpha=0.85)
    ax[1].set(xlabel="RUL at the cycle of minimum curvature", ylabel="Engines",
              title=f"Moment of maximum softness (median = {np.median(rul_min):.0f} cycles)")
    fig.suptitle(f"{ds} · Direction and timing of the loss of stiffness of the well")
    save_fig(fig, path)
    order = np.argsort(-np.abs(u.mean(0)))
    return {"dominant_sensors_lambda_min": [S[i] for i in order[:5]],
            "mean_cosine_with_p1": float(cosine.mean()),
            "RUL_median_min_curvature": float(np.median(rul_min)),
            "RUL_p25_p75_min_curvature": [float(np.percentile(rul_min, 25)), float(np.percentile(rul_min, 75))]}


def fig_alarms(al_tr, al_te, ds, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    v = al_tr[al_tr["alarm"]]
    ax[0].hist(v["RUL_alarm"], bins=20, color=BLUE, alpha=0.85)
    if len(v):
        ax[0].axvline(v["RUL_alarm"].median(), color=RED, lw=1.2, label=f"median = {v['RUL_alarm'].median():.0f}")
        ax[0].legend(frameon=False)
    ax[0].set(xlabel="True RUL at the moment of the alarm (cycles of anticipation)", ylabel="Engines",
              title=f"Train: alarm in {100 * al_tr['alarm'].mean():.0f} % of the engines; "
                    f"{int((v['alarm_cycle'] <= CFG['HEALTHY_CYCLES']).sum())} in the healthy phase")
    tr = pd.cut(al_te["RUL_last"], [0, 25, 50, 75, 100, 125, 1000], right=False,
                labels=["0–25", "25–50", "50–75", "75–100", "100–125", "≥125"])
    t = al_te.groupby(tr, observed=False)["alarm"].agg(["mean", "size"])
    ax[1].bar(t.index.astype(str), t["mean"].fillna(0), color=RED, alpha=0.8)
    for i, (mm, nn) in enumerate(zip(t["mean"].fillna(0), t["size"])):
        ax[1].text(i, mm + 0.02, f"n={nn}", ha="center", fontsize=8)
    ax[1].set(xlabel="True RUL at the last observed cycle", ylabel="fraction with alarm", ylim=(0, 1.1),
              title="Test: engines with loss of convexity before the cut-off")
    fig.suptitle(f"{ds} · Instability criterion: λ_min ≤ 0 for {CFG['ALARM_PERSISTENCE']} consecutive cycles")
    save_fig(fig, path)


def fig_quality(cal, ds, path):
    d = pd.DataFrame(cal).T
    d.index = [INDICATORS.get(i, i) for i in d.index]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(d))
    for j, (c, et, col) in enumerate([("monotonicity", "Monotonicity", BLUE),
                                      ("trend_mean", "Trendability (mean)", GREEN),
                                      ("prognosability", "Prognosability", ORANGE)]):
        ax.bar(x + (j - 1) * 0.26, d[c], 0.26, color=col, label=et)
    ax.set_xticks(x)
    ax.set_xticklabels(d.index, rotation=20, ha="right")
    ax.set(ylabel="value (1 = ideal)", ylim=(0, 1.05), title=f"{ds} · Quality of the health indicators (Coble and Hines, 2009)")
    ax.legend(frameon=False, ncol=3)
    save_fig(fig, path)


def fig_signatures(Dv, labels_list, centres, sil, S, ds, path):
    Z = PCA(2).fit_transform(Dv)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for c, col in zip([0, 1], [BLUE, RED]):
        ax[0].scatter(Z[labels_list == c, 0], Z[labels_list == c, 1], s=14, color=col,
                      label=f"group {c + 1} ({(labels_list == c).sum()} engines)")
    ax[0].set(xlabel="PC1", ylabel="PC2", title=f"Degradation vectors per engine (silhouette K = 2: {sil:.2f})")
    ax[0].legend(frameon=False)
    x = np.arange(len(S))
    ax[1].bar(x - 0.2, centres[0], 0.4, color=BLUE, label="group 1")
    ax[1].bar(x + 0.2, centres[1], 0.4, color=RED, label="group 2")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(S)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set(ylabel="mean drift (z)", title="Signature of each group in the sensor space")
    ax[1].legend(frameon=False)
    fig.suptitle(f"{ds} · Degradation signatures (end of life − start)")
    save_fig(fig, path)


def fig_test(res, ds, path):
    y, p = res["true"], res["pred"]
    lim = max(y.max(), CFG["RUL_MAX"]) * 1.05
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    ax[0].scatter(y, p, s=18, color=BLUE, alpha=0.75)
    ax[0].plot([0, lim], [0, lim], color=GREY, ls="--", lw=1, label="perfect prediction")
    ax[0].plot([CFG["RUL_MAX"], lim], [CFG["RUL_MAX"]] * 2, color=RED, ls=":", lw=1, label=f"cap = {CFG['RUL_MAX']}")
    r = res["capped"]
    ax[0].set(xlim=(0, lim), ylim=(0, lim), xlabel="True RUL", ylabel="Predicted RUL",
              title=f"RMSE = {r['RMSE']:.2f} · MAE = {r['MAE']:.2f} · Score = {r['Score']:.0f}")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].hist(p - target(y), bins=25, color=BLUE, alpha=0.85)
    ax[1].axvline(0, color=RED)
    ax[1].set(xlabel="Error = predicted − capped true (positive = late)", ylabel="Engines",
              title=f"Error distribution (bias = {r['bias']:+.2f})")
    fig.suptitle(f"{ds} · Hybrid model on test (last cycle of each engine, seed 0)")
    save_fig(fig, path)


def fig_test_trajectories(feat_te, res, ds, path):
    ids = sample_engines(feat_te.engine, 8, 1)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharey=True)
    for ax, m in zip(axes.flat, ids):
        msk = (feat_te["engine"] == m).values
        e = feat_te[msk]
        ax.plot(e["cycle"], target(e["RUL"]), color=GREY, label="true (capped)")
        ax.plot(e["cycle"], res["sequence"][msk], color=BLUE, label="predicted")
        ax.set(title=f"Engine {m}", xlabel="Cycle")
    axes[0, 0].set_ylabel("RUL")
    axes[1, 0].set_ylabel("RUL")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{ds} · Predicted RUL over the observed life (test, hybrid model)")
    save_fig(fig, path)


def fig_error_by_bin(mean_preds, true_, ds, path):
    y = target(true_)
    tr = pd.cut(true_, [0, 25, 50, 75, 100, 125, 1000], right=False,
                labels=["0–25", "25–50", "50–75", "75–100", "100–125", "≥125"])
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / len(CONFIGS)
    cats = tr.categories
    for j, c in enumerate(CONFIGS):
        e = pd.Series((mean_preds[c] - y) ** 2).groupby(np.asarray(tr), observed=False).mean() ** 0.5
        ax.bar(np.arange(len(cats)) + (j - len(CONFIGS) / 2 + 0.5) * w, e.reindex(cats).values, w,
               color=CONFIG_COLORS[c], label=CONFIG_NAMES[c])
    n = pd.Series(np.asarray(tr)).value_counts().reindex(cats).fillna(0).astype(int)
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels([f"{c}\n(n={n[c]})" for c in cats])
    ax.set(xlabel="True RUL (last observed cycle)", ylabel="RMSE in the bin",
           title=f"{ds} · Error by bin of true RUL (mean prediction across seeds)")
    ax.legend(frameon=False, fontsize=7, ncol=3)
    save_fig(fig, path)


def fig_importance(imp, ds, path):
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    d = imp.iloc[::-1]
    ax.barh(_block_labels(d["block"]), d["RMSE_increase_mean"], xerr=d["RMSE_increase_std"], color=BLUE, capsize=2)
    ax.axvline(0, color="k", lw=0.6)
    ax.set(xlabel="Increase in validation RMSE when the block is permuted",
           title=f"{ds} · Permutation importance (hybrid model, grouped CV on train)")
    save_fig(fig, path)


def fig_comparison(mean_preds, true_, comp, ds, path):
    y = target(true_)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
    _boxes(ax[0], [np.abs(mean_preds[c] - y) for c in CONFIGS], [CONFIG_NAMES[c] for c in CONFIGS],
           [CONFIG_COLORS[c] for c in CONFIGS], rot=20)
    ax[0].set(ylabel="|error| (cycles)", title="Absolute error per test engine (mean of seeds)")
    yy = np.arange(len(comp))
    ax[1].errorbar(comp["diff_RMSE"], yy, xerr=[comp["diff_RMSE"] - comp["CI95_low"], comp["CI95_high"] - comp["diff_RMSE"]],
                   fmt="o", color=BLUE, capsize=3)
    ax[1].axvline(0, color=RED, lw=1)
    ax[1].set_yticks(yy)
    ax[1].set_yticklabels([f"{CONFIG_NAMES[a]}\n(p Holm = {p:.2g})" for a, p in zip(comp["alternative"], comp["p_holm"])],
                          fontsize=8)
    ax[1].set(xlabel="RMSE(alternative) − RMSE(hybrid)  [> 0: the hybrid is better]",
              title="95 % bootstrap CI of the RMSE difference")
    fig.suptitle(f"{ds} · Statistical comparison between configurations")
    save_fig(fig, path)


def fig_sensitivity(sens, ds, path):
    params = [("healthy_cycles", "Healthy cycles (calibration and GB-RBM)", CFG["HEALTHY_CYCLES"]),
              ("reference_cycles", "Reference cycles v₀ per engine", CFG["REFERENCE_CYCLES"]),
              ("span_ewma", "Span of the EWMA filter", CFG["SPAN_EWMA"])]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for a, (param, et, base) in zip(ax, params):
        d = sens[sens["parameter"] == param].sort_values("value")
        a.plot(d["value"], d["test_RMSE"], "o-", color=BLUE, label="test")
        a.plot(d["value"], d["CV_RMSE"], "s--", color=RED, label="CV (train)")
        a.axvline(base, color=GREY, lw=1, label="value used")
        a.set(xlabel=et, ylabel="RMSE (hybrid model)")
        a.legend(frameon=False, fontsize=8)
    fig.suptitle(f"{ds} · Sensitivity to the preprocessing decisions (seed 0)")
    save_fig(fig, path)


# ---------------- global figures ----------------
def fig_global_ablation(summary, path):
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
    for a, met in zip(ax, ["RMSE", "Score"]):
        piv = summary.pivot(index="dataset", columns="config", values=f"{met}_mean")[CONFIGS]
        err = summary.pivot(index="dataset", columns="config", values=f"{met}_std")[CONFIGS]
        piv.plot.bar(ax=a, yerr=err, rot=0, width=0.84, capsize=2, color=[CONFIG_COLORS[c] for c in CONFIGS])
        a.set(ylabel=f"Test {met} (mean ± std across seeds)", xlabel="")
        if met == "Score":
            a.set_yscale("log")
        a.legend([CONFIG_NAMES[c] for c in CONFIGS], frameon=False, fontsize=7, ncol=2)
    fig.suptitle("Ablation study on the four subsets (true RUL capped at 125)")
    save_fig(fig, path)


def fig_global_literature(summary, path):
    dss = ["FD001", "FD002", "FD003", "FD004"]
    rows = {k: v for k, v in LITERATURE.items()}
    h = summary[summary["config"] == "hybrid"].set_index("dataset")
    rows["This work (hybrid)"] = {"RMSE": [h["RMSE_mean"].get(d, np.nan) for d in dss],
                                       "Score": [h["Score_mean"].get(d, np.nan) for d in dss]}
    cols = [GREY, "#b7b7b7", "#999999", BLUE]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.3))
    for a, met in zip(ax, ["RMSE", "Score"]):
        w = 0.8 / len(rows)
        for j, (k, v) in enumerate(rows.items()):
            a.bar(np.arange(4) + (j - len(rows) / 2 + 0.5) * w, v[met], w, label=k, color=cols[j % len(cols)])
        a.set_xticks(np.arange(4))
        a.set_xticklabels(dss)
        a.set(ylabel=met)
        if met == "Score":
            a.set_yscale("log")
        a.legend(frameon=False, fontsize=8)
    fig.suptitle("Comparison with published results (evaluation protocols differ between works)")
    save_fig(fig, path)


def fig_global_phenomenology(R, path):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.3))
    cols = dict(zip(["FD001", "FD002", "FD003", "FD004"], [BLUE, RED, GREEN, ORANGE]))
    for ds in sorted(cols):
        p = R / ds / "cache" / "features_train_seed0.csv.gz"
        if not p.exists():
            continue
        v = pd.read_csv(p, usecols=["RUL", "HI", "lambda_min"])
        v = v[v["RUL"] <= 250]
        g = v.groupby("RUL")
        ax[0].plot(-g["HI"].median().index, g["HI"].median().values, color=cols[ds], label=ds)
        ax[1].plot(-g["lambda_min"].median().index, g["lambda_min"].median().rolling(5, min_periods=1).mean().values,
                   color=cols[ds], label=ds)
        f = g["lambda_min"].apply(lambda s: (s <= 0).mean())
        ax[2].plot(-f.index, f.rolling(5, min_periods=1).mean().values, color=cols[ds], label=ds)
    ax[0].set(xlabel="Cycles to failure", ylabel="HI (median)", title="Health Indicator")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xlabel="Cycles to failure", ylabel=r"$\lambda_{\min}$ (median)", title="Minimum curvature")
    ax[2].set(xlabel="Cycles to failure", ylabel="fraction", ylim=(0, 1),
              title=r"Fraction of engines with $\lambda_{\min}\leq 0$")
    for a in ax:
        a.legend(frameon=False)
    fig.suptitle("Phenomenology common to the four subsets (train, seed 0)")
    save_fig(fig, path)


def fig_global_selection(R, path):
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for ds, c in zip(["FD001", "FD002", "FD003", "FD004"], [BLUE, RED, GREEN, ORANGE]):
        p, q = R / ds / "02_model_selection.csv", R / ds / "02_chosen_model.json"
        if not (p.exists() and q.exists()):
            continue
        t, picked = pd.read_csv(p), read_json(q)
        base = picked["references"]["gaussian_full_cov"]
        g = t.groupby("M")["nll_val"].min()
        ax.plot(g.index, g.values - base, "o-", color=c, label=f"{ds} (chosen M = {picked['M']})")
        ax.plot(picked["M"], picked["nll_val"] - base, "*", color=c, ms=14)
    ax.axhline(0, color="k", ls="--", lw=1, label="full-covariance Gaussian")
    ax.set_xticks(CFG["GRID_M"])
    ax.set(xlabel="Latent units M", ylabel="NLL val − NLL Gaussian (nats/sample)",
           title="Likelihood gain of the GB-RBM over a Gaussian (best λ per M)")
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, path)
