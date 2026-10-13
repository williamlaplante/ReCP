# ARCHIVED 2026-10-02: DFD-CP v1 (the inference/dfd.py method up to this date).  Superseded by v2 in inference/dfd.py.
# v1 = plain inverse link r = 1/z, prior mean mu0 = 1, per-bin plug-in weights beta(e / A m0) from a pilot solve (2 solves),
#      Gaussian intervals clipped at z = 0.05.  Kept unchanged for reproducibility.
# Import:  from archive.dfd_v1 import DFDCP
"""DFD-CP: Cox process with a Gaussian field on the inverse relative intensity, fitted by a DFD generalised posterior.

Model:      y_k ~ Pois(Lambda_k),  Lambda_k = e_k / z_k,  z = A theta,  theta ~ N(mu0 1, Q^{-1}),
            Q = Q_t(rho) ⊗ alpha Q0(kappa),  range = sqrt(8) / kappa,  sigma^2 = 1 / (4 pi kappa^2 alpha).
Loss:       l_k = beta_k (1/e_k^2) [y_k^2 z_k^2 - 2 e_k (y_k + 1) z_k]   -> Gaussian site on z_k,
            tau_k = 2 beta_k y_k^2 / e_k^2,    nu_k = 2 beta_k (y_k + 1) / e_k.
Posterior:  P = Q + A^T diag(tau) A,   P m = b = Q mu + A^T nu,   mu = mu0 1  (prior mean of z = lambda_bar / lambda).
Weights:    beta_k = H_k / J_k = beta_fn(Lambda_hat_k):
            solve 1 (pilot Lambda_hat = e) -> m0,   solve 2 (Lambda_hat = e / (A m0)) -> m.
Tuning:     binomial thinning  y_tr ~ Bin(y, q),  y_te = y - y_tr  (independent Poisson given lambda).
            Maximise  S(psi) + log pi(psi),  S = sum_k log Pois(y_te_k; (1-q) e_k / z_k(y_tr)),
            psi = (log range, log sigma[, atanh rho]),  pi = PC priors on (range, sigma) as in R-INLA.
            L-BFGS with the exact gradient of S by the adjoint method (two extra solves per split).
Spread:     theta_s = P^{-1} (b + R eps_1 + A^T (sqrt(tau) ⊙ eps_2)) ~ N(m, P^{-1}),  Q = R R^T  (perturb-and-solve).
Numerics:   everything sparse; every solve is one sparse Cholesky (CHOLMOD via scikit-sparse if installed, else SuperLU).
"""
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

from data import build_A, exposure

try:
    from sksparse.cholmod import cho_factor as cholmod          # scikit-sparse >= 0.5: object with .solve
except ImportError:
    try:
        from sksparse.cholmod import cholesky as cholmod        # scikit-sparse 0.4: callable factor
    except ImportError:
        cholmod = None


def factor(P):
    """Sparse Cholesky of the SPD matrix P.  Returns the solver b -> P^{-1} b  (b of shape (p,) or (p, k))."""
    P = sp.csc_matrix(P)
    if cholmod is None:
        return spla.splu(P, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve
    f = cholmod(P)
    solve = f.solve if hasattr(f, "solve") else f
    return lambda b: np.asarray(solve(b)).reshape(np.shape(b))


def beta_fn(Lam):
    """beta = H / J = Lambda^2 (Lambda + 1) / (2 (Lambda^2 + 4 Lambda + 1))."""
    return Lam**2 * (Lam + 1) / (2 * (Lam**2 + 4 * Lam + 1))


def beta_grad(Lam):
    """d beta / d Lambda."""
    N, D = Lam**3 + Lam**2, 2 * (Lam**2 + 4 * Lam + 1)
    return ((3 * Lam**2 + 2 * Lam) * D - N * (4 * Lam + 8)) / D**2


def poisson_logpmf(y, Lam):
    return y * np.log(Lam) - Lam - gammaln(y + 1)


def ar1(T, rho):
    """Stationary AR(1) with unit marginal variance: precision Q_t, dQ_t / d rho, and B with Q_t = B^T B."""
    s = 1 - rho**2
    off = sp.diags([np.ones(T - 1), np.ones(T - 1)], [-1, 1])
    d, dd = np.full(T, 1 + rho**2), np.full(T, 2 * rho)
    d[[0, -1]], dd[[0, -1]] = 1.0, 0.0
    M = sp.diags(d) - rho * off
    B = sp.diags([np.r_[1.0, np.full(T - 1, 1 / np.sqrt(s))], np.full(T - 1, -rho / np.sqrt(s))], [0, -1])
    return M / s, (sp.diags(dd) - off) / s + M * (2 * rho / s**2), B


class DFDCP:
    def __init__(self, basis, bins, q=0.8, n_splits=1, seed=0, n_samples=500,
                 prior_range=(0.05, 0.05), prior_sigma=(2.0, 0.05), mu0=1.0, m_quad=2):
        """q: thinning probability (train fraction).  n_splits: thinning splits averaged in the score.
        mu0: prior mean of z = lambda_bar / lambda (1 = flat intensity).
        prior_range = (r0, a): P(range < r0) = a.  prior_sigma = (s0, a): P(sigma > s0) = a  (R-INLA's defaults here).
        n_samples: perturb-and-solve draws for the posterior spread."""
        self.basis, self.bins = basis, bins
        self.q, self.n_splits, self.seed, self.n_samples = q, n_splits, seed, n_samples
        self.mu0 = mu0
        self.A = build_A(basis, bins, m_quad)                                  # sparse (K, p)

        # Q0(kappa) = kappa^4 C + 2 kappa^2 G + H,  H = G C^{-1} G
        c = basis.C.diagonal()
        self.C, self.G = sp.diags(c).tocsr(), sp.csr_matrix(basis.G)
        self.H = (self.G @ sp.diags(1 / c) @ self.G).tocsr()
        self.C_isqrt = sp.diags(1 / np.sqrt(c))

        # PC priors (d = 2):  pi(range) ∝ range^{-2} exp(-lam_r / range),  pi(sigma) ∝ exp(-lam_s sigma)
        (r0, a_r), (s0, a_s) = prior_range, prior_sigma
        self.lam_r, self.lam_s = -np.log(a_r) * r0, -np.log(a_s) / s0

    # ---------------------------------------------------------------- hyperparameters and prior
    @staticmethod
    def hyper(psi):
        """psi = (log range, log sigma[, atanh rho])  ->  (alpha, kappa, rho)."""
        kappa = np.sqrt(8.0) / np.exp(psi[0])
        alpha = 1.0 / (4 * np.pi * kappa**2 * np.exp(2 * psi[1]))
        rho = np.tanh(psi[2]) if len(psi) > 2 else 0.0
        return alpha, kappa, rho

    def log_prior(self, psi):
        """log pi(psi) (PC priors, including the Jacobian of the log transform) and its gradient."""
        lp = -psi[0] - self.lam_r * np.exp(-psi[0]) + psi[1] - self.lam_s * np.exp(psi[1])
        grad = np.zeros(len(psi))
        grad[:2] = -1 + self.lam_r * np.exp(-psi[0]), 1 - self.lam_s * np.exp(psi[1])
        return lp, grad

    def prior(self, psi):
        """Q = Q_t(rho) ⊗ alpha Q0(kappa)  and  [dQ / dpsi_j]."""
        alpha, kappa, rho = self.hyper(psi)
        Q0 = kappa**4 * self.C + 2 * kappa**2 * self.G + self.H
        dQ0 = 2 * (self.H - kappa**4 * self.C)                                 # d(Q0 / alpha-scale) / d log range
        if self.T == 1:
            return alpha * Q0, [alpha * dQ0, -2 * alpha * Q0]
        Qt, dQt, _ = ar1(self.T, rho)
        return sp.kron(Qt, alpha * Q0), [sp.kron(Qt, alpha * dQ0), sp.kron(Qt, -2 * alpha * Q0),
                                         sp.kron(dQt * (1 - rho**2), alpha * Q0)]

    # ---------------------------------------------------------------- the two solves
    def sites(self, y, e, beta):
        """tau_k = 2 beta_k y_k^2 / e_k^2,  nu_k = 2 beta_k (y_k + 1) / e_k."""
        return 2 * beta * y**2 / e**2, 2 * beta * (y + 1) / e

    def solve(self, y, e, Q):
        """Solve 1 (pilot beta(e)) -> weights beta(e / A m0) -> solve 2."""
        A, mu = self.At, np.full(Q.shape[0], self.mu0)                      # prior mean mu = mu0 1
        Q1 = Q @ mu
        tau0, nu0 = self.sites(y, e, beta_fn(e))
        solve0 = factor(Q + A.T @ sp.diags(tau0) @ A)
        m0 = solve0(Q1 + A.T @ nu0)

        z0 = np.maximum(A @ m0, 1e-6)
        Lam_hat = e / z0
        tau, nu = self.sites(y, e, beta_fn(Lam_hat))
        b = Q1 + A.T @ nu
        solve2 = factor(Q + A.T @ sp.diags(tau) @ A)
        return SimpleNamespace(m0=m0, z0=z0, Lam_hat=Lam_hat, solve0=solve0, tau=tau, b=b, solve2=solve2, m=solve2(b))

    # ---------------------------------------------------------------- tuning
    def split(self, y):
        """n_splits binomial thinnings:  y_tr ~ Bin(y, q),  y_te = y - y_tr.  Returns (R, n) arrays."""
        rng = np.random.default_rng(self.seed)
        y_int = np.asarray(y).astype(int)
        Y_tr = np.stack([rng.binomial(y_int, self.q) for _ in range(self.n_splits)]).astype(float)
        return Y_tr, y_int - Y_tr

    def score(self, psi, Y_tr, Y_te):
        """S(psi) = mean over splits of sum_k log Pois(y_te_k; (1-q) e_k / z_k),  and its exact gradient:
        dS/dpsi_j = lam^T dQ_j (mu - m) + eta^T dQ_j (mu - m0),   P lam = A^T g,   P0 eta = A^T w."""
        Q, dQ = self.prior(psi)
        A, e = self.At, self.q * self.e
        S, grad = 0.0, np.zeros(len(psi))
        for y, y_te in zip(Y_tr, Y_te):
            s = self.solve(y, e, Q)
            z = A @ s.m
            Lam = (1 - self.q) * self.e / np.maximum(z, 0.05)
            S += poisson_logpmf(y_te, Lam).sum()

            # Adjoint through solve 2:  g = dS/dz
            g = np.where(z > 0.05, -(y_te - Lam) / z, 0.0)
            lam = s.solve2(A.T @ g)

            # ... and through the weights into solve 1:  d(nu - z ⊙ tau)/d beta = r
            r = 2 * (y + 1) / e - 2 * y**2 * z / e**2
            w = np.where(s.z0 > 1e-6, (A @ lam) * r * beta_grad(s.Lam_hat) * (-e / s.z0**2), 0.0)
            eta = s.solve0(A.T @ w)

            grad += [lam @ (D @ (self.mu0 - s.m)) + eta @ (D @ (self.mu0 - s.m0)) for D in dQ]
        return S / len(Y_tr), grad / len(Y_tr)

    def tune(self, Y_tr, Y_te, range0=None, sigma0=0.5, rho0=0.5):
        """L-BFGS-B on psi, minimising -(S + log pi) per bin."""
        x0, x1, y0, y1 = self.bins.extent
        diam = np.hypot(x1 - x0, y1 - y0)
        h = max(x1 - x0, y1 - y0) / (max(self.basis.shape) - 1)                 # node spacing
        psi0 = [np.log(0.2 * diam if range0 is None else range0), np.log(sigma0)]
        bounds = [(np.log(2 * h), np.log(10 * diam)), (np.log(0.01), np.log(10.0))]
        if self.T > 1:
            psi0, bounds = psi0 + [np.arctanh(rho0)], bounds + [(-3.0, 3.0)]
        n = Y_te.shape[1]

        def fun(psi):
            S, dS = self.score(psi, Y_tr, Y_te)
            lp, dlp = self.log_prior(psi)
            return -(S + lp) / n, -(dS + dlp) / n

        self.opt = minimize(fun, np.array(psi0), jac=True, method="L-BFGS-B", bounds=bounds)
        return self.opt.x

    # ---------------------------------------------------------------- end-to-end
    def fit(self, y, range0=None, sigma0=0.5, rho0=0.5):
        """y: (K,) or (T, K) counts.  Tune (range, sigma[, rho]), then the posterior at those values."""
        t0 = time.time()

        # Data
        y = np.atleast_2d(np.asarray(y, dtype=float))
        self.T = y.shape[0]
        self.y = y.ravel()
        self.e = np.tile(np.asarray(exposure(y, self.bins)), self.T)
        self.At = sp.kron(sp.identity(self.T), self.A).tocsr() if self.T > 1 else self.A

        # Tune hyperparameters
        Y_tr, Y_te = self.split(self.y)
        self.psi = self.tune(Y_tr, Y_te, range0, sigma0, rho0)
        self.alpha, self.kappa, self.rho = self.hyper(self.psi)
        self.range, self.sigma = float(np.exp(self.psi[0])), float(np.exp(self.psi[1]))

        # Posterior mean at the tuned values, and its spread
        Q, _ = self.prior(self.psi)
        s = self.solve(self.y, self.e, Q)
        self.m, self.beta = s.m, beta_fn(s.Lam_hat)
        self.z_var = self.spread(s)
        self.t_fit = time.time() - t0
        return self

    def spread(self, s, batch=100):
        """Var(z_k) from perturb-and-solve draws  theta = P^{-1} (b + R eps_1 + A^T (sqrt(tau) eps_2)),
        R = R_t ⊗ sqrt(alpha) (kappa^2 C + G) C^{-1/2},  R_t = B^T  (so Q = R R^T and Cov(theta) = P^{-1})."""
        R = np.sqrt(self.alpha) * (self.kappa**2 * self.C + self.G) @ self.C_isqrt
        if self.T > 1:
            R = sp.kron(ar1(self.T, self.rho)[2].T, R)
        A, z = self.At, self.At @ s.m
        rng = np.random.default_rng(self.seed + 1)
        ss = np.zeros(A.shape[0])
        for n in np.diff(np.r_[0:self.n_samples:batch, self.n_samples]):
            eps1 = rng.standard_normal((R.shape[1], n))
            eps2 = rng.standard_normal((A.shape[0], n))
            Z = A @ s.solve2(s.b[:, None] + R @ eps1 + A.T @ (np.sqrt(s.tau)[:, None] * eps2))
            ss += ((Z - z[:, None]) ** 2).sum(axis=1)
        return ss / self.n_samples

    # ---------------------------------------------------------------- outputs
    @staticmethod
    def link(z):
        """lambda / lambda_bar = 1 / z, truncated at z = 0.05."""
        return 1.0 / np.maximum(z, 0.05)

    def marginals(self):
        """z_k ≈ N(a_k^T m, Var z_k)."""
        return self.At @ self.m, self.z_var

    def rate_interval(self, level=0.95):
        """(lo, median, hi) of lambda_k / lambda_bar = 1 / z_k."""
        mean, var = self.marginals()
        q = norm.ppf(0.5 + level / 2) * np.sqrt(var)
        r1, r2 = self.link(mean - q), self.link(mean + q)
        return tuple(self._unflatten(v) for v in (np.minimum(r1, r2), self.link(mean), np.maximum(r1, r2)))

    def predictive_logpmf(self, y_new, n_gh=40):
        """log ∫ Pois(y_new_k; e_k / z) N(z; mean_k, var_k) dz   (Gauss-Hermite)."""
        mean, var = self.marginals()
        x, w = np.polynomial.hermite_e.hermegauss(n_gh)
        z = mean[:, None] + np.sqrt(var)[:, None] * x[None, :]
        lp = poisson_logpmf(np.ravel(y_new)[:, None], self.e[:, None] * self.link(z))
        return self._unflatten(logsumexp(lp, b=w / w.sum(), axis=1))

    def _unflatten(self, v):
        return v.reshape(self.T, -1) if self.T > 1 else v
