"""Numerical verification of every equation used (Sec. 3.2.2-3.2.6; table in Sec. 4.8)."""
import numpy as np
from scipy.special import logsumexp

from .gbrbm import GBRBM, binary_table


def verify_equations(mod, X, seed=0, h=1e-5):
    """Check each analytical expression against an independent computation:
      - Eq. 18 (gradient) and Eq. 24 (Hessian) against centred finite differences;
      - fluctuation-response relation H_F(v) = I - Cov_{p(h|v)}[W h], computing the
        posterior covariance by explicit enumeration of h;
      - asymptotic limit H_F -> I far from the data (saturated latent units);
      - spectral bound lambda_min >= 1 - s_max^2/4 on every observed state;
      - residual of the hypothesis, rejected in Sec. 3.2.5, that the singular vectors of W
        are eigenvectors of H_F (they only give bounds: Eqs. 30 and 32);
      - partition function against numerical integration (small model) and block
        enumeration against direct enumeration;
      - exact NLL gradient against finite differences;
      - exact sampler: sample mean against the analytical mean a + W E[h]."""
    rng = np.random.default_rng(seed)
    V = X[rng.choice(len(X), 25, replace=False)]
    E = np.eye(mod.D)
    g_num = np.stack([(mod.free_energy(V + h * E[i]) - mod.free_energy(V - h * E[i])) / (2 * h)
                      for i in range(mod.D)], axis=1)
    H_num = np.stack([(mod.gradient_F(V + h * E[i]) - mod.gradient_F(V - h * E[i])) / (2 * h)
                      for i in range(mod.D)], axis=2)
    lam = mod.hessian_spectrum(X)[:, 0]
    P = np.linalg.svd(mod.W)[0]
    Hp = mod.hessian(V) @ P[:, 0]
    res_svd = np.linalg.norm(Hp - (Hp @ P[:, 0])[:, None] * P[:, 0], axis=1)

    # fluctuation-response relation, with p(h|v) ∝ exp(x(v)^T h) enumerated explicitly
    r4 = np.random.default_rng(4)
    mp = GBRBM(4, 6, r4, 0.9)
    mp.a, mp.b = r4.normal(size=4), r4.normal(size=6)
    Hb = binary_table(6)
    err_fr = 0.0
    for v in r4.normal(size=(6, 4)) * 2:
        lw = Hb @ mp.x(v[None])[0]
        w = np.exp(lw - logsumexp(lw))
        m = w @ Hb
        cov_h = (Hb - m).T @ (w[:, None] * (Hb - m))
        err_fr = max(err_fr, np.abs(np.eye(4) - mp.W @ cov_h @ mp.W.T - mp.hessian(v[None])[0]).max())

    # asymptotic limit: far from the data the latent units saturate
    u = rng.normal(size=(10, mod.D))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    lam_inf = mod.hessian_spectrum(1e4 * u)[:, 0]

    # partition function: small model (D = 2, M = 3) integrated on a fine grid
    r2 = np.random.default_rng(1)
    small = GBRBM(2, 3, r2, 0.8)
    small.a, small.b = r2.normal(0, 0.5, 2), r2.normal(0, 0.5, 3)
    g = np.linspace(-15, 15, 1501)
    G1, G2 = np.meshgrid(g, g)
    logZ_grid = logsumexp(-small.free_energy(np.c_[G1.ravel(), G2.ravel()])) + 2 * np.log(g[1] - g[0])

    # block enumeration against direct enumeration (M = 13)
    r5 = np.random.default_rng(5)
    md = GBRBM(mod.D, 13, r5, 0.5)
    md.a, md.b = r5.normal(size=mod.D), r5.normal(size=13)
    Hd = binary_table(13)
    qd = Hd @ md.b + 0.5 * np.sum((md.a + Hd @ md.W.T) ** 2, axis=1) - 0.5 * md.a @ md.a
    wd = np.exp(qd - logsumexp(qd))
    L_dir = 0.5 * md.D * np.log(2 * np.pi) + logsumexp(qd)
    L_blk, Eh_blk, Ehh_blk = md.model_moments()
    err_blocks = max(abs(L_dir - L_blk), np.abs(wd @ Hd - Eh_blk).max(),
                     np.abs(Hd.T @ (wd[:, None] * Hd) - Ehh_blk).max())

    # exact NLL gradient against finite differences (small model)
    r3 = np.random.default_rng(3)
    mp2 = GBRBM(3, 4, r3, 0.7)
    mp2.a, mp2.b = r3.normal(size=3), r3.normal(size=4)
    vp = r3.normal(size=(50, 3)) * 2
    gex, err_ml = mp2.exact_nll_grad(vp), 0.0
    for nm in "Wab":
        Pm = getattr(mp2, nm)
        for i in np.ndindex(Pm.shape):
            o = Pm[i]
            Pm[i] = o + 1e-6
            f1 = mp2.nll(vp)
            Pm[i] = o - 1e-6
            f2 = mp2.nll(vp)
            Pm[i] = o
            err_ml = max(err_ml, abs((f1 - f2) / 2e-6 - gex[nm][i]))

    # exact sampler
    vs, _ = mod.sample(200000, np.random.default_rng(6))
    _, Eh, _ = mod.model_moments()
    z_sampling = float(np.max(np.abs(vs.mean(0) - (mod.a + mod.W @ Eh)) / (vs.std(0) / np.sqrt(len(vs)))))

    r = {"max_error_gradient_eq18": float(np.abs(g_num - mod.gradient_F(V)).max()),
         "max_error_hessian_eq24": float(np.abs(H_num - mod.hessian(V)).max()),
         "hessian_symmetric": bool(np.allclose(mod.hessian(V), np.transpose(mod.hessian(V), (0, 2, 1)))),
         "fluctuation_response_error": float(err_fr),
         "lambda_min_far_from_data": [float(lam_inf.min()), float(lam_inf.max())],
         "convexity_bound": float(mod.convexity_bound()),
         "lambda_min_observed": float(lam.min()),
         "bound_holds": bool(np.all(lam >= mod.convexity_bound() - 1e-10)),
         "bound_slack": float(lam.min() - mod.convexity_bound()),
         "mean_residual_svd_eigenvector": float(res_svd.mean()),
         "max_residual_svd_eigenvector": float(res_svd.max()),
         "logZ_exact_test_model": float(small.log_Z()),
         "logZ_numerical_integration": float(logZ_grid),
         "error_logZ": float(abs(small.log_Z() - logZ_grid)),
         "block_enumeration_error": float(err_blocks),
         "max_error_exact_NLL_gradient": float(err_ml),
         "sampling_max_mean_deviation_in_SE": z_sampling}
    assert r["max_error_gradient_eq18"] < 1e-6, r
    assert r["max_error_hessian_eq24"] < 1e-6, r
    assert r["fluctuation_response_error"] < 1e-10, r
    assert r["bound_holds"], r
    assert r["error_logZ"] < 1e-6, r
    assert r["block_enumeration_error"] < 1e-9, r
    assert r["max_error_exact_NLL_gradient"] < 1e-6, r
    assert z_sampling < 6, r
    return r
