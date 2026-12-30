"""Gaussian-Bernoulli RBM with exact likelihood, training and model selection (Sec. 3.2, 4.3).

All the physics is written explicitly in NumPy: the partition function, the log-likelihood
and its gradient are computed EXACTLY by enumerating the 2^M latent states in two blocks.
"""
import copy
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from .config import CFG, log


def softplus(x):
    return np.logaddexp(0.0, x)


_BINARY_TABLES = {}


def binary_table(m):
    """The 2^m binary configurations of m units (one per row)."""
    if m not in _BINARY_TABLES:
        if m == 0:
            _BINARY_TABLES[m] = np.zeros((1, 0))
        else:
            idx = np.arange(2 ** m, dtype=np.int64)
            _BINARY_TABLES[m] = ((idx[:, None] >> np.arange(m)) & 1).astype(float)
    return _BINARY_TABLES[m]


class GBRBM:
    """GB-RBM with unit visible variance (Eqs. 5-6, Sec. 3.2.1):

        H(v,h) = 1/2 ||v - a||^2 - b^T h - v^T W h
        x(v)   = W^T v + b                                      (Sec. 3.2.2)
        F(v)   = 1/2 ||v - a||^2 - sum_j ln(1 + e^{x_j(v)})      (Eq. 12)
               = E_conf(v) + F_lat(v)
        p(v)   = exp(-F(v)) / Z

    E_conf = 1/2||v - a||^2 is the harmonic confinement energy and F_lat the free energy
    of the latent layer (always <= 0): the latent units "stabilise" the configurations
    that the model considers probable.

    Exact partition function. Integrating out v (Gaussian) in H(v, h):
        Z = (2 pi)^{D/2} sum_h exp( c^T h + 1/2 h^T J h ),   c = b + W^T a,  J = W^T W.
    The marginal p(h) ∝ exp(c^T h + 1/2 h^T J h) is a fully connected Boltzmann machine
    over h, and v | h ~ N(a + W h, I): the GB-RBM is a mixture of 2^M identity-covariance
    Gaussians with means a + W h. The sum is computed EXACTLY by splitting
    h = (h1, h2): q(h) = q1(h1) + q2(h2) + h1^T J12 h2, which turns the sum of 2^M
    terms into matrix operations of size 2^(M/2) x 2^(M/2)."""

    def __init__(self, D, M, rng=None, std_init=0.01):
        rng = np.random.default_rng(0) if rng is None else rng
        self.D, self.M = D, M
        self.W = rng.normal(0.0, std_init, size=(D, M))
        self.a = np.zeros(D)
        self.b = np.zeros(M)

    def clone(self):
        return copy.deepcopy(self)

    def vector(self):
        return np.concatenate([self.W.ravel(), self.a, self.b])

    def from_vector(self, th):
        D, M = self.D, self.M
        self.W = th[:D * M].reshape(D, M).copy()
        self.a = th[D * M:D * M + D].copy()
        self.b = th[D * M + D:].copy()

    # ---- conditionals and Gibbs sampling ----
    def x(self, v):
        return v @ self.W + self.b

    def p_h(self, v):
        return expit(self.x(v))

    def mean_v(self, h):
        return h @ self.W.T + self.a

    def gibbs(self, v, k, rng):
        for _ in range(k):
            p = self.p_h(v)
            h = (rng.random(p.shape) < p).astype(float)
            v = self.mean_v(h) + rng.standard_normal(v.shape)       # v | h ~ N(a + Wh, I)
        return v

    # ---- thermodynamic quantities ----
    def confinement_energy(self, v):
        return 0.5 * np.sum((v - self.a) ** 2, axis=1)

    def latent_energy(self, v):
        return -np.sum(softplus(self.x(v)), axis=1)

    def free_energy(self, v):                                      # Eq. 12
        return self.confinement_energy(v) + self.latent_energy(v)

    def gradient_F(self, v):                                       # Eq. 18
        return (v - self.a) - self.p_h(v) @ self.W.T

    def latent_variance(self, v):                                  # Eq. 22
        p = self.p_h(v)
        return p * (1.0 - p)

    def hessian(self, v):                                          # Eqs. 24-25
        """H_F(v) = I - W Lambda(v) W^T = I - Cov_{p(h|v)}[W h] (fluctuation-response
        relation: the curvature is the harmonic stiffness minus the posterior covariance
        of the latent means)."""
        lam = self.latent_variance(v)
        return np.eye(self.D)[None] - np.einsum("dm,bm,em->bde", self.W, lam, self.W)

    def hessian_spectrum(self, v, vectors=False, batch=4096):
        vals, vecs = [], []
        for i in range(0, len(v), batch):
            if vectors:
                e, u = np.linalg.eigh(self.hessian(v[i:i + batch]))
                vals.append(e)
                vecs.append(u)
            else:
                vals.append(np.linalg.eigvalsh(self.hessian(v[i:i + batch])))
        return (np.concatenate(vals), np.concatenate(vecs)) if vectors else np.concatenate(vals)

    def reconstruction(self, v):
        return self.mean_v(self.p_h(v))

    def singular_values(self):
        return np.linalg.svd(self.W, compute_uv=False)

    def convexity_bound(self):
        """lambda_min(H_F) >= 1 - s_max^2/4, because 0 <= Var(h_j|v) <= 1/4 implies
        W Lambda W^T <= (1/4) W W^T (Loewner order). This is Eq. 32 (Sec. 3.2.5):
        s_max >= 2 is a NECESSARY condition for the well to be able to lose convexity."""
        return 1.0 - 0.25 * self.singular_values()[0] ** 2

    # ---- EXACT partition function and moments ----
    def _blocks(self):
        c = self.b + self.W.T @ self.a
        J = self.W.T @ self.W
        m1 = (self.M + 1) // 2
        H1, H2 = binary_table(m1), binary_table(self.M - m1)
        q1 = H1 @ c[:m1] + 0.5 * np.einsum("ni,ij,nj->n", H1, J[:m1, :m1], H1)
        q2 = H2 @ c[m1:] + 0.5 * np.einsum("ni,ij,nj->n", H2, J[m1:, m1:], H2)
        Q = q1[:, None] + q2[None, :] + (H1 @ J[:m1, m1:]) @ H2.T
        return Q, H1, H2, m1

    def log_Z(self):
        return 0.5 * self.D * np.log(2 * np.pi) + logsumexp(self._blocks()[0])

    def model_moments(self):
        """Exact log Z, E[h] and E[h h^T] under the model marginal p(h)."""
        Q, H1, H2, m1 = self._blocks()
        L = logsumexp(Q)
        P = np.exp(Q - L)
        r1, r2 = P.sum(1), P.sum(0)
        Eh = np.concatenate([H1.T @ r1, H2.T @ r2])
        Ehh = np.empty((self.M, self.M))
        Ehh[:m1, :m1] = H1.T @ (r1[:, None] * H1)
        Ehh[m1:, m1:] = H2.T @ (r2[:, None] * H2)
        X = H1.T @ (P @ H2)
        Ehh[:m1, m1:], Ehh[m1:, :m1] = X, X.T
        return 0.5 * self.D * np.log(2 * np.pi) + L, Eh, Ehh

    def nll_samples(self, v, logZ=None):
        """-ln p(v) of each sample (nats)."""
        return self.free_energy(v) + (self.log_Z() if logZ is None else logZ)

    def nll(self, v, logZ=None):
        return float(np.mean(self.nll_samples(v, logZ)))

    def sample(self, n, rng):
        """EXACT samples from the model: h ~ p(h) by enumeration and v | h ~ N(a + Wh, I)."""
        Q, H1, H2, _ = self._blocks()
        P = np.exp(Q - logsumexp(Q)).ravel()
        idx = rng.choice(P.size, size=n, p=P / P.sum())
        i1, i2 = np.divmod(idx, H2.shape[0])
        H = np.hstack([H1[i1], H2[i2]])
        return self.mean_v(H) + rng.standard_normal((n, self.D)), H

    # ---- gradients with respect to the parameters ----
    def grad_params_F(self, v):
        """Batch means of the analytical derivatives of Eq. 12:
             dF/dW_ij = -v_i sigma(x_j),   dF/da = -(v - a),   dF/db_j = -sigma(x_j)"""
        p = self.p_h(v)
        return {"W": -(v.T @ p) / len(v), "a": -(v - self.a).mean(0), "b": -p.mean(0)}

    def exact_nll_grad(self, v, moments=None):
        """EXACT gradient of the mean NLL (maximum likelihood, no CD approximation):
             dNLL/dtheta = < dF/dtheta >_data + d ln Z / dtheta,
             d ln Z/dW = E[v h^T] = a E[h]^T + W E[h h^T],  d ln Z/da = W E[h],  d ln Z/db = E[h]."""
        dat = self.grad_params_F(v)
        _, Eh, Ehh = self.model_moments() if moments is None else moments
        return {"W": dat["W"] + np.outer(self.a, Eh) + self.W @ Ehh,
                "a": dat["a"] + self.W @ Eh,
                "b": dat["b"] + Eh}


class Adam:
    """Adam (Kingma and Ba, 2015), written explicitly (only for CD-k / PCD-k)."""

    def __init__(self, mod, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.mod, self.lr, self.b1, self.b2, self.eps, self.t = mod, lr, b1, b2, eps, 0
        self.m = {k: 0.0 for k in "Wab"}
        self.s = {k: 0.0 for k in "Wab"}

    def step(self, g):
        self.t += 1
        for k in g:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g[k]
            self.s[k] = self.b2 * self.s[k] + (1 - self.b2) * g[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            sh = self.s[k] / (1 - self.b2 ** self.t)
            setattr(self.mod, k, getattr(self.mod, k) - self.lr * mh / (np.sqrt(sh) + self.eps))


def train_ml(X_tr, X_val, M, l2, seed):
    """EXACT maximum likelihood (Sec. 4.3) with L-BFGS on all the training data at once
    (deterministic gradient, no sampling noise):

        min_theta  NLL_train(theta) + (l2/2) ||W||^2

    The penalty is equivalent to a Gaussian prior on W (MAP estimate) and is chosen by
    validation. At every iteration the EXACT validation NLL is computed; the parameters
    with the lowest validation NLL are kept, and training stops when L-BFGS converges
    (gradient or relative improvement below the tolerance) or after PATIENCE_LBFGS
    iterations without improvement on validation."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    mod = GBRBM(X_tr.shape[1], M, rng, CFG["STD_INIT_W"])
    ev = mod.clone()

    last_ = {"theta": None, "logZ": None}

    def target(th):
        mod.from_vector(th)
        mom = mod.model_moments()
        last_["theta"], last_["logZ"] = th.copy(), mom[0]
        f = float(np.mean(mod.free_energy(X_tr)) + mom[0] + 0.5 * l2 * np.sum(mod.W ** 2))
        g = mod.exact_nll_grad(X_tr, mom)
        g["W"] = g["W"] + l2 * mod.W
        return f, np.concatenate([g["W"].ravel(), g["a"], g["b"]])

    hist = {k: [] for k in ["iteration", "nll_train", "nll_val", "s_max"]}
    best = {"nll_val": np.inf, "theta": mod.vector(), "it": 0}
    n_it = [0]

    def tracking(intermediate_result):
        n_it[0] += 1
        ev.from_vector(intermediate_result.x)
        # L-BFGS accepts the last evaluated point: its log Z is reused when it matches
        lz = last_["logZ"] if np.array_equal(intermediate_result.x, last_["theta"]) else ev.log_Z()
        nv = ev.nll(X_val, lz)
        s = ev.singular_values()[0]
        hist["iteration"].append(n_it[0])
        hist["nll_train"].append(float(intermediate_result.fun - 0.5 * l2 * np.sum(ev.W ** 2)))
        hist["nll_val"].append(nv)
        hist["s_max"].append(float(s))
        if nv < best["nll_val"] - CFG["TOL_IMPROVEMENT"]:
            best.update(nll_val=nv, theta=intermediate_result.x.copy(), it=n_it[0])
        if n_it[0] - best["it"] >= CFG["PATIENCE_LBFGS"]:
            raise StopIteration

    r = minimize(target, mod.vector(), jac=True, method="L-BFGS-B", callback=tracking,
                 options=dict(maxiter=CFG["LBFGS_MAXITER"], maxfun=4 * CFG["LBFGS_MAXITER"],
                              maxcor=CFG["LBFGS_MEMORY"], gtol=CFG["LBFGS_GTOL"],
                              ftol=CFG["LBFGS_FTOL"]))
    mod.from_vector(best["theta"])
    lz = mod.log_Z()
    stop = "validation patience" if "StopIteration" in str(r.message) else str(r.message)
    info = {"M": M, "l2": l2, "variant": "Exact ML (L-BFGS)", "iterations": n_it[0],
            "best_iteration": best["it"], "stop": stop,
            "nll_val": mod.nll(X_val, lz), "nll_train": mod.nll(X_tr, lz),
            "s_max": float(mod.singular_values()[0]), "convexity_bound": float(mod.convexity_bound()),
            "seconds": time.time() - t0}
    return mod, pd.DataFrame(hist), info


def train_cd(X_tr, X_val, M, l2, kind, k, seed):
    """Contrastive Divergence (Sec. 4.3), as a comparison with exact ML.

    It minimises L = <F(v)>_data - <F(v~)>_model + (l2/2)||W||^2, whose gradient is the CD
    rule: <dF/dtheta>_data - <dF/dtheta>_{v~} + l2 W, with v~ obtained by k Gibbs steps
    from the data (CD-k) or from a persistent chain (PCD-k; Tieleman, 2008).
    Adam optimiser on mini-batches. Every EVAL_EVERY_CD epochs the EXACT validation NLL is
    computed; the best model is kept, and training stops after PATIENCE_CD epochs without
    improvement."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    mod = GBRBM(X_tr.shape[1], M, rng, CFG["STD_INIT_W"])
    opt = Adam(mod, CFG["LR_CD"])
    B = CFG["BATCH_CD"]
    chain = None
    hist = {k_: [] for k_ in ["epoch", "nll_train", "nll_val", "s_max"]}
    best = {"nll_val": np.inf, "model": mod.clone(), "epoch": 0}
    ep = 0
    for ep in range(1, CFG["MAX_EPOCHS_CD"] + 1):
        perm = rng.permutation(len(X_tr))
        for i in range(0, len(X_tr) - B + 1, B):
            v_pos = X_tr[perm[i:i + B]]
            if kind == "PCD":
                chain = v_pos.copy() if chain is None else chain
                chain = mod.gibbs(chain, k, rng)
                v_neg = chain
            else:
                v_neg = mod.gibbs(v_pos, k, rng)
            gp, gn = mod.grad_params_F(v_pos), mod.grad_params_F(v_neg)
            g = {q: gp[q] - gn[q] for q in gp}
            g["W"] = g["W"] + l2 * mod.W
            opt.step(g)
        if ep == 1 or ep % CFG["EVAL_EVERY_CD"] == 0:
            lz = mod.log_Z()
            nt, nv = mod.nll(X_tr, lz), mod.nll(X_val, lz)
            if not (np.isfinite(nt) and np.isfinite(nv)):
                break
            for c_, v_ in zip(hist, [ep, nt, nv, float(mod.singular_values()[0])]):
                hist[c_].append(v_)
            if nv < best["nll_val"] - CFG["TOL_IMPROVEMENT"]:
                best = {"nll_val": nv, "model": mod.clone(), "epoch": ep}
            if ep - best["epoch"] >= CFG["PATIENCE_CD"]:
                break
    m = best["model"]
    lz = m.log_Z()
    info = {"M": M, "l2": l2, "variant": f"{kind}-{k}", "iterations": ep, "best_iteration": best["epoch"],
            "stop": "validation patience" if ep < CFG["MAX_EPOCHS_CD"] else "maximum epochs",
            "nll_val": m.nll(X_val, lz), "nll_train": m.nll(X_tr, lz),
            "s_max": float(m.singular_values()[0]), "convexity_bound": float(m.convexity_bound()),
            "seconds": time.time() - t0}
    return m, pd.DataFrame(hist), info


def nll_references(X_tr, X_val):
    """Reference models to put the GB-RBM NLL in context (nats/sample):
       - isotropic unit-variance Gaussian (the GB-RBM with M = 0),
       - full-covariance Gaussian fitted by maximum likelihood."""
    D = X_tr.shape[1]
    mu = X_tr.mean(0)
    iso = 0.5 * D * np.log(2 * np.pi) + 0.5 * np.mean(np.sum((X_val - mu) ** 2, axis=1))
    S = np.cov(X_tr, rowvar=False)
    _, logdet = np.linalg.slogdet(S)
    diff_ = X_val - mu
    maha = np.einsum("nd,de,ne->n", diff_, np.linalg.inv(S), diff_)
    full = 0.5 * (D * np.log(2 * np.pi) + logdet + np.mean(maha))
    return {"gaussian_isotropic_M0": float(iso), "gaussian_full_cov": float(full)}


def grouped_standard_error(d, groups):
    """Standard error of the mean of d with dependence within each group (engine):
    Var(mean) = G/(G-1) * sum_g (sum_{i in g}(d_i - mean))^2 / N^2."""
    d = np.asarray(d, float)
    s = pd.Series(d - d.mean()).groupby(np.asarray(groups)).sum().values
    G = len(s)
    return float(np.sqrt(G / max(G - 1, 1) * np.sum(s ** 2)) / len(d))


def one_standard_error_rule(table, nll_samples, engines_val):
    """One-standard-error rule (Hastie, Tibshirani and Friedman, 2009), in a paired version
    grouped by engine: among the models whose validation NLL exceeds that of the best one by
    less than one standard error of the difference, the simplest is chosen (smallest M and,
    for equal M, strongest regularisation)."""
    t = table.copy()
    i_best = t["nll_val"].idxmin()
    base = nll_samples[(int(t.loc[i_best, "M"]), float(t.loc[i_best, "l2"]))]
    diff_, ee = [], []
    for _, f in t.iterrows():
        d = nll_samples[(int(f["M"]), float(f["l2"]))] - base
        diff_.append(float(d.mean()))
        ee.append(grouped_standard_error(d, engines_val))
    t["diff_best"], t["se_diff"] = diff_, ee
    t["within_1SE"] = t["diff_best"] <= t["se_diff"]
    picked = t[t["within_1SE"]].sort_values(["M", "l2"], ascending=[True, False]).iloc[0]
    return t, picked


def select_model(X_tr, X_val, engines_val):
    """Selection of (M, l2) by exact validation NLL with the 1-SE rule.
    The grid is extended while the optimum lies on an edge: if the chosen model has the
    largest M evaluated, M + 4 is tried (up to M_MAX); if the best model has the weakest
    regularisation evaluated, l2 / 3 is tried (down to L2_MIN)."""
    rows, nll_m = [], {}

    def evaluate(M, l2):
        mod, _, inf = train_ml(X_tr, X_val, M, l2, 0)
        nll_m[(M, float(l2))] = mod.nll_samples(X_val)
        rows.append(inf)
        log(f"    M = {M:2d}  l2 = {l2:7.0e}: NLL val = {inf['nll_val']:.4f}  NLL train = {inf['nll_train']:.4f}"
            f"  best it. {inf['best_iteration']:4d}/{inf['iterations']:4d}  s_max = {inf['s_max']:.3f}"
            f"  ({inf['seconds']:.0f} s)")

    for M in CFG["GRID_M"]:
        for l2 in CFG["GRID_L2"]:
            evaluate(M, l2)
    while True:
        table, picked = one_standard_error_rule(pd.DataFrame(rows), nll_m, engines_val)
        M_max = int(table["M"].max())
        best = table.loc[table["nll_val"].idxmin()]
        l2_min = float(table.loc[table["M"] == best["M"], "l2"].min())
        if int(picked["M"]) == M_max and M_max + 4 <= CFG["M_MAX"]:
            log(f"    The chosen model lies on the edge of the M grid: extending to M = {M_max + 4}")
            evaluate(M_max + 4, float(picked["l2"]))
        elif float(best["l2"]) == l2_min and l2_min / 3 >= CFG["L2_MIN"]:
            log(f"    The best model has the weakest regularisation evaluated: extending to λ = {l2_min / 3:.1e}")
            evaluate(int(best["M"]), l2_min / 3)
        else:
            break
    return table, picked
