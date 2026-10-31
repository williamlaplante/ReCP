"""DFD-CP v2.4: Cox process with a Gaussian field on the offset inverse relative intensity, DFD generalised posterior.
(v1, plug-in weights with two solves, is archived in archive/dfd_v1.py.)

Model:      y_k ~ Pois(Lambda_k),  Lambda_k = e_k r_k,  r_k = lambda_k / lambda_bar = 1 / z_k - c,
            z = A theta,  0 < z_k <= 1/c,  theta ~ N(mu0 1, Q^{-1}),  mu0 = 1 / (1 + c)  (flat intensity: r = 1),
            Q = Q_t(rho) ⊗ alpha Q0(kappa),  range = sqrt(8) / kappa,  sigma^2 = 1 / (4 pi kappa^2 alpha).
            c >= 0 is an offset in the link: c z = expit(log c - log r), log-like for r near c, inverse for r >> c.
            Default c = typical relative intensity (typical_rate): the geometric mean, over blocks of bins with
            expected count >= 10, of the block relative intensity (Y_b + 1/2) / E_b.  The link is a logistic function
            of log r centred at log c, so c is set to the average log relative intensity; the half count keeps empty
            blocks finite, so that c > 0 even when most of the region is empty (v2.3; v2.2 used the median, which is 0
            when more than half of the blocks are empty).  c = 0 gives the plain inverse link.
Loss:       DFD of the superposed count y_k + w_k,  w_k ~ Pois(c e_k) independent  (mean e_k / z_k, Poisson superposition),
            averaged over w_k (closed form, the loss is quadratic in the count)  ->  Gaussian site on z_k:
            tau_k = 2 beta_k [(y_k + c e_k)^2 + c e_k] / e_k^2,    nu_k = 2 beta_k (y_k + c e_k + 1) / e_k.
Weights:    beta_k = H / J of this averaged loss at Lambda = e_k (data-free; posterior variance = sandwich variance),
            H = 2 (L' + L'^2) / e^2,  J = Var_y of the gradient,  L' = Lambda + c e   (beta_offset; c = 0: beta_fn).
Posterior:  P = Q + A^T diag(tau) A,   P m = b = Q mu + A^T nu,   mu = mu0 1   (ONE solve);
            theta | y ~ N(m, P^{-1}) truncated to 0 < z <= 1/c.
Tuning:     binomial thinning  y_tr ~ Bin(y, q),  y_te = y - y_tr  (independent Poisson given lambda).
            Maximise  S(psi) + log pi(psi),  S = sum_k Y'_k log L'_k - L'_k  (held-out superposed counts),
            Y'_k = y_te_k + c (1-q) e_k,  L'_k = (1-q) e_k / z_k(y_tr),
            psi = (log range, log sigma[, atanh rho]),  pi = PC priors on (range, sigma) as in R-INLA.
            L-BFGS with the exact gradient of S by the adjoint method (one extra solve per split), started at
            sigma = 0.5 (default); sigma0 = (0.5, 2.0) also starts at sigma = 2 and keeps the better optimum, since S can
            have several local optima (used for the point patterns, experiments/E2; v2.4: one start by default);
            range >= half the node spacing (v2.2; was 2 node spacings, where L-BFGS could stall on very clustered data).
Spread:     theta_s = P^{-1} (b + R eps_1 + A^T (sqrt(tau) ⊙ eps_2)) ~ N(m, P^{-1}),  Q = R R^T  (perturb-and-solve);
            intervals from the marginal of z_k truncated to (0, 1/c] (closed-form quantiles), mapped by r = 1/z - c.
Numerics:   everything sparse; every solve is one sparse Cholesky (CHOLMOD via scikit-sparse).  Without scikit-sparse,
            importing this module raises an error, unless DFDCP_ALLOW_SUPERLU=1 is set: then SciPy's SuperLU is used,
            with a warning (4-6x slower; do not report those times).
"""
import os
import time
import warnings
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri, xlogy

from data import build_A, exposure
from inference import predictive

try:
    from sksparse.cholmod import cho_factor as cholmod          # scikit-sparse >= 0.5: object with .solve
except ImportError:
    try:
        from sksparse.cholmod import cholesky as cholmod        # scikit-sparse 0.4: callable factor
    except ImportError:
        cholmod = None

if cholmod is None:
    if os.environ.get("DFDCP_ALLOW_SUPERLU") != "1":
        raise ImportError("DFD-CP: CHOLMOD (scikit-sparse) not found. Activate the conda env DSM (conda activate DSM). "
                          "To run with SciPy's SuperLU anyway (4-6x slower; times not comparable), set DFDCP_ALLOW_SUPERLU=1.")
    warnings.warn("DFD-CP: CHOLMOD not found, using SciPy's SuperLU (4-6x slower): do not report these compute times.",
                  stacklevel=2)

Z_MIN = 1e-3           # floor on z in the tuning score (z <= 0 can occur before truncation)
R_MIN = 1e-6           # floor on the relative rate in the outputs (r = 0 at the bound z = 1/c)


def factor(P):
    """Sparse Cholesky of the SPD matrix P.  Returns the solver b -> P^{-1} b  (b of shape (p,) or (p, k))."""
    P = sp.csc_matrix(P)
    if cholmod is None:
        return spla.splu(P, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve
    f = cholmod(P)
    solve = f.solve if hasattr(f, "solve") else f
    return lambda b: np.asarray(solve(b)).reshape(np.shape(b))


def beta_fn(Lam):
    """beta = H / J for the plain Poisson DFD loss (c = 0):  Lambda^2 (Lambda + 1) / (2 (Lambda^2 + 4 Lambda + 1))."""
    return Lam**2 * (Lam + 1) / (2 * (Lam**2 + 4 * Lam + 1))


def beta_offset(Lam, c, e):
    """beta = H / J for the DFD loss averaged over w ~ Pois(c e), y ~ Pois(Lam), at the truth z = e / (Lam + c e).
    Unweighted gradient / 2 = a (y^2 + 2 c e y) + d y + const,  a = z / e^2,  d = (2 c z - 1) / e.
    c = 0 gives beta_fn(Lam)."""
    Lp = Lam + c * e
    z = e / Lp
    a, d = z / e**2, (2 * c * z - 1) / e
    var = a**2 * (4 * Lam**3 + 6 * Lam**2 + Lam) + 2 * a * d * (2 * Lam**2 + Lam) + d**2 * Lam
    return 2 * (Lp + Lp**2) / e**2 / (4 * var)


def typical_rate(y, e, bins, min_count=10):
    """Typical relative intensity: the geometric mean, over blocks of b x b bins (b smallest with b^2 mean(e) >= min_count),
    of the block relative intensity (Y_b + 1/2) / E_b.  y, e: (T, K); bins with e = 0 are ignored; blocks over all
    time steps.  The half count keeps empty blocks finite, so the result is > 0 even when most blocks are empty."""
    y, e = np.atleast_2d(y), np.atleast_2d(e)
    n1, n2 = bins.n1, bins.n2
    b = max(1, int(np.ceil(np.sqrt(min_count / e[e > 0].mean()))))
    starts1, starts2 = np.arange(0, n1, b), np.arange(0, n2, b)
    block = lambda M: np.add.reduceat(np.add.reduceat(M.reshape(n1, n2), starts1, axis=0), starts2, axis=1).ravel()
    Ys = np.concatenate([block(yt) for yt in y])
    Es = np.concatenate([block(et) for et in e])
    keep = Es > 0
    return float(np.exp(np.mean(np.log((Ys[keep] + 0.5) / Es[keep]))))


poisson_logpmf = predictive.poisson_logpmf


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
    version = "v2.4"

    def __init__(self, basis, bins, q=0.8, n_splits=1, seed=0, n_samples=500,
                 prior_range=(0.05, 0.05), prior_sigma=(2.0, 0.05), c="typical", mu0=None, m_quad=2):
        """q: thinning probability (train fraction).  n_splits: thinning splits averaged in the score.
        c: link offset, "typical" (typical relative intensity on blocks of bins, set in fit; see typical_rate)
           or a number >= 0 (0 = plain inverse link).
        mu0: prior mean of z (None: 1 / (1 + c), the value at flat intensity).
        prior_range = (r0, a): P(range < r0) = a.  prior_sigma = (s0, a): P(sigma > s0) = a  (R-INLA's defaults here).
        n_samples: perturb-and-solve draws for the posterior spread."""
        self.basis, self.bins = basis, bins
        self.q, self.n_splits, self.seed, self.n_samples = q, n_splits, seed, n_samples
        self.c_arg, self.mu0_arg = c, mu0
        self.A = build_A(basis, bins, m_quad)                                  # sparse (K, p)

        # Q0(kappa) = kappa^4 C + 2 kappa^2 G + H,  H = G C^{-1} G
        cdiag = basis.C.diagonal()
        self.C, self.G = sp.diags(cdiag).tocsr(), sp.csr_matrix(basis.G)
        self.H = (self.G @ sp.diags(1 / cdiag) @ self.G).tocsr()
        self.C_isqrt = sp.diags(1 / np.sqrt(cdiag))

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

    # ---------------------------------------------------------------- the solve
    def sites(self, y, e):
        """Averaged superposed DFD sites (tau, nu) and the data-free weights beta = beta_offset(e, c, e).
        Bins with e = 0 (outside the window) carry no data: tau = nu = 0."""
        c, obs = self.c, e > 0
        tau, nu, beta = np.zeros_like(e), np.zeros_like(e), np.zeros_like(e)
        y, e = y[obs], e[obs]
        beta[obs] = beta_offset(e, c, e)
        tau[obs] = 2 * beta[obs] * ((y + c * e) ** 2 + c * e) / e**2
        nu[obs] = 2 * beta[obs] * (y + c * e + 1) / e
        return tau, nu, beta

    def solve(self, y, e, Q):
        """One solve:  P m = Q mu + A^T nu,  P = Q + A^T diag(tau) A."""
        A, mu = self.At, np.full(Q.shape[0], self.mu0)
        tau, nu, beta = self.sites(y, e)
        b = Q @ mu + A.T @ nu
        solve = factor(Q + A.T @ sp.diags(tau) @ A)
        return SimpleNamespace(m=solve(b), b=b, tau=tau, beta=beta, solve=solve)

    # ---------------------------------------------------------------- tuning
    def split(self, y):
        """n_splits binomial thinnings:  y_tr ~ Bin(y, q),  y_te = y - y_tr.  Returns (R, n) arrays."""
        rng = np.random.default_rng(self.seed)
        y_int = np.asarray(y).astype(int)
        Y_tr = np.stack([rng.binomial(y_int, self.q) for _ in range(self.n_splits)]).astype(float)
        return Y_tr, y_int - Y_tr

    def score(self, psi, Y_tr, Y_te):
        """S(psi) = mean over splits of sum_k Y'_k log L'_k - L'_k  (held-out superposed counts, constants dropped),
        Y'_k = y_te_k + c (1-q) e_k,  L'_k = (1-q) e_k / z_k(y_tr);  exact gradient
        dS/dpsi_j = lam^T dQ_j (mu - m),   P lam = A^T g,   g = dS/dz."""
        Q, dQ = self.prior(psi)
        A, e, e_te = self.At, self.q * self.e, (1 - self.q) * self.e
        S, grad = 0.0, np.zeros(len(psi))
        for y, y_te in zip(Y_tr, Y_te):
            s = self.solve(y, e, Q)
            z = A @ s.m
            zc = np.maximum(z, Z_MIN)
            Yp, Lp = y_te + self.c * e_te, e_te / zc
            S += (xlogy(Yp, Lp) - Lp).sum()
            g = np.where(z > Z_MIN, -(Yp - Lp) / zc, 0.0)
            lam = s.solve(A.T @ g)
            grad += [lam @ (D @ (self.mu0 - s.m)) for D in dQ]
        return S / len(Y_tr), grad / len(Y_tr)

    def tune(self, Y_tr, Y_te, range0=None, sigma0=(0.5,), rho0=0.5):
        """L-BFGS-B on psi, minimising -(S + log pi) per bin, from each starting sigma in sigma0; keeps the best."""
        x0, x1, y0, y1 = self.bins.extent
        diam = np.hypot(x1 - x0, y1 - y0)
        h = max(x1 - x0, y1 - y0) / (max(self.basis.shape) - 1)                 # node spacing
        psi0 = [np.log(0.2 * diam if range0 is None else range0), 0.0]
        bounds = [(np.log(0.5 * h), np.log(10 * diam)), (np.log(0.01), np.log(10.0))]   # range >= half a node spacing
        if self.T > 1:
            psi0, bounds = psi0 + [np.arctanh(rho0)], bounds + [(-3.0, 3.0)]
        n = Y_te.shape[1]

        def fun(psi):
            S, dS = self.score(psi, Y_tr, Y_te)
            lp, dlp = self.log_prior(psi)
            return -(S + lp) / n, -(dS + dlp) / n

        best = None
        for s0 in np.atleast_1d(sigma0):
            psi0[1] = np.log(s0)
            opt = minimize(fun, np.array(psi0), jac=True, method="L-BFGS-B", bounds=bounds)
            if best is None or opt.fun < best.fun:
                best = opt
        self.opt = best
        return best.x

    # ---------------------------------------------------------------- end-to-end
    def fit(self, y, range0=None, sigma0=(0.5,), rho0=0.5, psi=None):
        """y: (K,) or (T, K) counts.  Set c, tune (range, sigma[, rho]), then the posterior at those values.
        psi: fixed (log range, log sigma[, atanh rho]) instead of tuning."""
        t0 = time.time()

        # Data
        y = np.atleast_2d(np.asarray(y, dtype=float))
        self.T = y.shape[0]
        self.y = y.ravel()
        self.e = np.tile(np.asarray(exposure(y, self.bins)), self.T)
        self.At = sp.kron(sp.identity(self.T), self.A).tocsr() if self.T > 1 else self.A

        # Link offset and prior mean
        if self.c_arg == "typical":
            self.c = typical_rate(self.y.reshape(self.T, -1), self.e.reshape(self.T, -1), self.bins)
        else:
            self.c = float(self.c_arg)
        self.mu0 = 1.0 / (1.0 + self.c) if self.mu0_arg is None else float(self.mu0_arg)

        # Tune hyperparameters (unless given)
        if psi is None:
            Y_tr, Y_te = self.split(self.y)
            self.psi = self.tune(Y_tr, Y_te, range0, sigma0, rho0)
        else:
            self.psi = np.asarray(psi, dtype=float)
        self.alpha, self.kappa, self.rho = self.hyper(self.psi)
        self.range, self.sigma = float(np.exp(self.psi[0])), float(np.exp(self.psi[1]))

        # Posterior mean at the tuned values, and its spread
        Q, _ = self.prior(self.psi)
        s = self.solve(self.y, self.e, Q)
        self.m, self.beta = s.m, s.beta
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
            Z = A @ s.solve(s.b[:, None] + R @ eps1 + A.T @ (np.sqrt(s.tau)[:, None] * eps2))
            ss += ((Z - z[:, None]) ** 2).sum(axis=1)
        return ss / self.n_samples

    # ---------------------------------------------------------------- outputs
    def link(self, z):
        """Relative rate r = lambda / lambda_bar = 1 / z - c  (floored at R_MIN)."""
        return np.maximum(1.0 / z - self.c, R_MIN)

    def marginals(self):
        """z_k ≈ N(a_k^T m, Var z_k) before truncation to (0, 1/c]."""
        return self.At @ self.m, self.z_var

    def z_quantile(self, p):
        """Quantile p of z_k under N(mean_k, var_k) truncated to (0, 1/c]  (closed form)."""
        mean, var = self.marginals()
        sd = np.sqrt(var)
        Fa = ndtr(-mean / sd)
        Fb = ndtr((1 / self.c - mean) / sd) if self.c > 0 else np.ones_like(mean)
        z = mean + sd * ndtri(np.clip(Fa + p * (Fb - Fa), 1e-15, 1 - 1e-15))
        z_max = 1 / self.c if self.c > 0 else np.inf
        return np.clip(z, 1e-12, z_max)

    def rate_interval(self, level=0.95):
        """(lo, median, hi) of r_k = 1 / z_k - c, from the truncated marginal of z_k."""
        a = (1 - level) / 2
        z_lo, z_med, z_hi = (self.z_quantile(p) for p in (a, 0.5, 1 - a))
        return tuple(self._unflatten(v) for v in (self.link(z_hi), self.link(z_med), self.link(z_lo)))

    # ---------------------------------------------------------------- predictive of new counts (see inference/predictive.py)
    def rate_nodes(self, n_q=40):
        """Relative-rate nodes r(z) at the n_q midpoint quantiles of the truncated marginal of z_k, equal weights."""
        Z = np.stack([self.z_quantile(p) for p in (np.arange(n_q) + 0.5) / n_q], axis=1)
        return self.link(Z), np.full(n_q, 1.0 / n_q)

    def predictive_logpmf(self, y_new, scale=1.0):
        """log p(y_new_k),  y_new_k ~ Pois(scale e_k r_k)  (scale = (1-q)/q: held-out part of a thinning)."""
        R, w = self.rate_nodes()
        return self._unflatten(predictive.logpmf(np.ravel(y_new), scale * self.e[:, None] * R, w))

    def predictive_pit(self, y_new, scale=1.0, seed=0):
        """Randomised PIT values of y_new (uniform if calibrated)."""
        R, w = self.rate_nodes()
        return self._unflatten(predictive.pit(np.ravel(y_new), scale * self.e[:, None] * R, w, np.random.default_rng(seed)))

    def predictive_interval(self, level=0.95, scale=1.0):
        """Central predictive interval (lo, hi) for new counts."""
        R, w = self.rate_nodes()
        return tuple(self._unflatten(v) for v in predictive.interval(level, scale * self.e[:, None] * R, w))

    def _unflatten(self, v):
        return v.reshape(self.T, -1) if self.T > 1 else v
