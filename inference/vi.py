"""VI baseline: Gaussian variational inference for the binned LGCP, on the weights of the SPDE mesh.

Model (the one R-INLA fits, as in inference/mcmc.py):
    y_k ~ Pois(e_k exp(u_k)),   u = A theta,   theta ~ N(mu 1, Q^{-1}),   e_k = lambda_bar |S_k| (data.exposure),
    Q = alpha Q0(kappa)  (basis.py: SPDE, nu = 1),  kappa = sqrt(8) / range,  alpha from the marginal sd sigma,
    A the bin averages of the basis (data.build_A).  Same mesh, bins and exposures as ReCP and R-INLA.
Approximation:  q(theta) = N(m, Sigma).  mu is a point estimate outside q (R-INLA and MCMC give it a flat prior and
integrate it out).
Objective:  maximise over m, Sigma, mu, range, sigma
    ELBO + log pi(log range, log sigma),
    ELBO = sum_k [y_k ((A m)_k + log e_k) - lambda_k - log y_k!] - KL(q || N(mu 1, Q^{-1})),
    lambda_k = E_q[e_k exp(u_k)] = e_k exp((A m)_k + v_k / 2),   v_k = (A Sigma A^T)_kk,
    with pi the PC priors of R-INLA and ReCP on the log scale (ReCP.log_prior).  Bins outside the window (e_k = 0)
    are left out of the sum.
Optimum in Sigma:  Sigma^{-1} = P = Q + A^T diag(d) A  with d = lambda (Opper & Archambeau 2009), so only d (one number
per bin) and m are optimised and every matrix is sparse; there are no inducing points.

Fit.  Inner loop, for fixed (mu, range, sigma): damped natural-gradient steps of length t in (0, 1],
    d_k <- d_k + t (lambda_k - d_k) / (1 + lambda_k v_k^2),
    P = Q + A^T diag(d) A  (new d),   m <- m + t P^{-1} [A^T (y - lambda) - Q (m - mu 1)],
with t halved until the ELBO does not decrease, until max_k |lambda_k - d_k| / (1 + d_k) < tol and
g^T P^{-1} g < tol (g the bracket above).  The factor 1 / (1 + lambda_k v_k^2) only changes the path (fewer steps on
strongly clustered data), not the fixed point d = lambda.  The ELBO of q = N(m, P^{-1}) is exact at every iterate,
since tr(Q P^{-1}) = p - sum_k d_k v_k.
Outer loop: L-BFGS-B over (mu, log range, log sigma).  At the inner optimum the ELBO is stationary in (m, Sigma), so its
gradient is the partial one (S = P^{-1}, z = m - mu 1):
    d/dmu = 1^T Q z,     d/dpsi_j = -1/2 [ tr(dQ_j S) + z^T dQ_j z - tr(dQ_j Q^{-1}) ].

v_k and the traces need only the entries of P^{-1} (and Q^{-1}) on the sparsity pattern of Q, computed by selected
inversion (`selinv` package), which is given CHOLMOD's ordering.  The ordering depends only on the pattern, so it is
read once per instance: reading it at every factorisation leaks memory in scikit-sparse (see inference/recp.py).
Requires scikit-sparse and selinv.  One thread.
"""
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm

from basis import alpha_from_sigma, kappa_from_range
from data import build_A, exposure
from inference import predictive, recp

try:
    import selinv
except ImportError:
    selinv = None


class VI:
    link_name = "log"
    log_prior = recp.ReCP.log_prior                                # PC priors on (log range, log sigma)

    def __init__(self, basis, bins, seed=0, timeout=None, prior_range=(0.05, 0.05), prior_sigma=(2.0, 0.05),
                 m_quad=2, tol=1e-4, max_inner=200):
        """prior_range = (r0, a): P(range < r0) = a.  prior_sigma = (s0, a): P(sigma > s0) = a.
        timeout: seconds (TimeoutError).  seed: unused (the fit is deterministic).  tol, max_inner: inner loop."""
        if selinv is None:
            raise ImportError("VI needs the selinv package (selected inversion)")
        if recp.cholmod is None:
            raise ImportError("VI needs scikit-sparse (CHOLMOD)")
        self.basis, self.bins, self.timeout, self.tol, self.max_inner = basis, bins, timeout, tol, max_inner
        (r0, a_r), (s0, a_s) = prior_range, prior_sigma
        self.lam_r, self.lam_s = -np.log(a_r) * r0, -np.log(a_s) / s0

        A = sp.csr_matrix(build_A(basis, bins, m_quad))                                # (K, p) bin averages
        A.eliminate_zeros()
        A.sort_indices()
        assert np.all(np.diff(A.indptr) == 4), "each bin should touch exactly the 4 nodes of its cell"
        self.A = A
        p = self.p = A.shape[1]

        # One sparsity pattern U for Q and P:  that of C + G + G C^{-1} G + A^T A  (as in ReCP)
        cdiag = basis.C.diagonal()
        C, G = sp.diags(cdiag).tocsr(), sp.csr_matrix(basis.G)
        H = (G @ sp.diags(1 / cdiag) @ G).tocsr()
        U = sp.csc_matrix(abs(C) + abs(G) + abs(H) + abs(A.T @ A))
        U.sum_duplicates()
        U.sort_indices()
        self._indptr, self._indices = U.indptr, U.indices
        self._row = U.indices.astype(np.int64)
        self._col = np.repeat(np.arange(p, dtype=np.int64), np.diff(U.indptr))
        keys = self._col * p + self._row
        self._Cd, self._Gd, self._Hd = (self._on_pattern(M, keys) for M in (C, G, H))

        # Position in U of the 4 x 4 block of each bin, and the weights a_ka a_kb
        nodes, w = A.indices.reshape(-1, 4).astype(np.int64), A.data.reshape(-1, 4)
        block = nodes[:, None, :] * p + nodes[:, :, None]                              # (K, 4, 4): key of (row a, col b)
        self._blk = np.searchsorted(keys, block)
        assert np.all(keys[self._blk] == block)
        self._ww = w[:, :, None] * w[:, None, :]
        self._perm = self._pos = None

    # ---------------------------------------------------------------- sparse algebra on the pattern U
    def _on_pattern(self, M, keys):
        M = sp.csc_matrix(M)
        M.sum_duplicates()
        M.sort_indices()
        k = np.repeat(np.arange(self.p, dtype=np.int64), np.diff(M.indptr)) * self.p + M.indices
        pos = np.searchsorted(keys, k)
        assert np.all(keys[pos] == k)
        out = np.zeros(len(keys))
        out[pos] = M.data
        return out

    def _matrix(self, data):
        return sp.csc_matrix((data, self._indices, self._indptr), shape=(self.p, self.p))

    def _factor(self, data):
        """CHOLMOD factor of the matrix with values `data` on U: (solve, log determinant)."""
        solve = recp.factor(self._matrix(data))
        if self._perm is None:
            self._perm = solve.perm                                  # depends on U only: read once (memory, see recp)
        return solve, float(solve._f.logdet())

    def _selected_inverse(self, data):
        """Entries of the inverse on the pattern U (same order as `data`)."""
        _, S, iperm = selinv.selinvfull(sp.tril(self._matrix(data), format="csc"),
                                        np.array(self._perm, dtype=np.int32, order="C", copy=True))
        if not S.has_sorted_indices:
            S.sort_indices()
        if self._pos is None or self._pos[0] != S.nnz or not np.array_equal(self._pos[1], iperm):
            n = self.p
            keys = np.repeat(np.arange(n, dtype=np.int64), np.diff(S.indptr)) * n + S.indices
            i, j = iperm[self._row].astype(np.int64), iperm[self._col].astype(np.int64)
            pos = np.full(len(i), -1, dtype=np.int64)
            for q in (np.minimum(i, j) * n + np.maximum(i, j), np.maximum(i, j) * n + np.minimum(i, j)):
                at = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
                pos = np.where((pos < 0) & (keys[at] == q), at, pos)
            if np.any(pos < 0):
                raise RuntimeError("selinv: entries of the pattern are missing from the selected inverse")
            self._pos = (S.nnz, iperm.copy(), pos)
        return S.data[self._pos[2]]

    # ---------------------------------------------------------------- inner loop: q for fixed (mu, range, sigma)
    def _precision(self, Qd, d):
        """P = Q + A^T diag(d) A on the pattern U: its values, a solver and its log determinant."""
        if self.timeout is not None and time.perf_counter() - self._t0 > self.timeout:
            raise TimeoutError(f"VI over {self.timeout:.0f} s")
        Pd = Qd + np.bincount(self._blk.ravel(), weights=(self._ww * d[:, None, None]).ravel(), minlength=len(Qd))
        solve, logdetP = self._factor(Pd)
        return SimpleNamespace(d=d, Pd=Pd, solve=solve, logdetP=logdetP)

    def _state(self, m, P, mu, Qd, logdetQ):
        """ELBO and related quantities of q = N(m, P^{-1}),  P = Q + A^T diag(d) A."""
        S = self._selected_inverse(P.Pd)
        v = (self._ww * S[self._blk]).sum(axis=(1, 2))
        eta = self.A @ m
        lam = np.zeros(self.A.shape[0])
        obs = self._obs
        with np.errstate(over="ignore"):
            lam[obs] = self.e[obs] * np.exp(eta[obs] + v[obs] / 2)
        z = m - mu
        Qz = self._matrix(Qd) @ z
        F = (self.y[obs] @ (eta[obs] + self._loge) - lam.sum() - self._lgam
             - 0.5 * (z @ Qz - P.d @ v + P.logdetP - logdetQ))
        return SimpleNamespace(m=m, d=P.d, solve=P.solve, S=S, v=v, lam=lam, Qz=Qz, F=F)

    def _inner(self, mu, Qd, logdetQ, m, d):
        """Maximise the ELBO over (m, d) from the given start.  Returns (state, converged)."""
        s = self._state(m, self._precision(Qd, d), mu, Qd, logdetQ)
        if not np.isfinite(s.F):                                                       # bad warm start
            m, d = self._cold(mu)
            s = self._state(m, self._precision(Qd, d), mu, Qd, logdetQ)
        t = 1.0
        for it in range(self.max_inner):
            g = self.A.T @ (self.y - s.lam) - s.Qz
            dec = g @ s.solve(g)
            if np.max(np.abs(s.lam - s.d) / (1 + s.d)) < self.tol and dec < self.tol:
                return s, True
            while True:
                d_new = s.d + t * (s.lam - s.d) / (1 + s.lam * s.v**2)      # weight in (0, 1]: d stays >= 0
                if np.all(np.isfinite(d_new)) and d_new.max() < 1e15:
                    P = self._precision(Qd, d_new)
                    new = self._state(s.m + t * P.solve(g), P, mu, Qd, logdetQ)
                    if np.isfinite(new.F) and new.F >= s.F - 1e-12 * abs(s.F):
                        break
                t /= 2
                if t < 1e-10:
                    return s, False
            s, t = new, min(1.0, 2 * t)
            self.n_iter += 1
        return s, False

    def _cold(self, mu):
        m = np.full(self.p, mu)
        d = np.where(self._obs, self.e * np.exp(mu), 0.0)
        return m, d

    # ---------------------------------------------------------------- outer loop
    def _objective(self, x):
        """-(ELBO + log prior) and its gradient at x = (mu, log range, log sigma)."""
        mu, psi = float(x[0]), x[1:]
        kappa = kappa_from_range(np.exp(psi[0]))
        alpha = alpha_from_sigma(kappa, np.exp(psi[1]))
        Qd = alpha * (kappa**4 * self._Cd + 2 * kappa**2 * self._Gd + self._Hd)
        dQ = (2 * alpha * (self._Hd - kappa**4 * self._Cd), -2 * Qd)                   # d/dlog range, d/dlog sigma
        logdetQ = self._factor(Qd)[1]
        SQ = self._selected_inverse(Qd)
        if self._warm is None:
            m, d = self._cold(mu)
        else:
            m, d = self._warm[0] + (mu - self._warm[2]), self._warm[1]
        s, ok = self._inner(mu, Qd, logdetQ, m, d)
        self._warm = (s.m, s.d, mu)
        z = s.m - mu
        grad = [s.Qz.sum()]
        grad += [-0.5 * (D @ s.S + z @ (self._matrix(D) @ z) - D @ SQ) for D in dQ]
        lp, dlp = self.log_prior(psi)
        self.n_eval += 1
        self._last = (x.copy(), s, ok)
        return -(s.F + lp), -(np.array(grad) + np.r_[0.0, dlp])

    def fit(self, y):
        self._t0 = time.perf_counter()
        self.y = np.asarray(y, float).ravel()
        self.e = np.asarray(exposure(self.y, self.bins), float)
        self._obs = self.e > 0                                                          # bins inside the window
        self.y = np.where(self._obs, self.y, 0.0)
        self._loge = np.log(self.e[self._obs])
        self._lgam = gammaln(self.y + 1).sum()
        self.n_iter = self.n_eval = 0
        self._warm = None

        x0, x1, y0, y1 = self.bins.extent
        diam = np.hypot(x1 - x0, y1 - y0)
        h = max(x1 - x0, y1 - y0) / (max(self.basis.shape) - 1)                         # node spacing
        bounds = [(-20.0, 20.0), (np.log(0.5 * h), np.log(10 * diam)), (np.log(0.01), np.log(recp.SIGMA_MAX_START))]
        start = np.array([0.0, np.log(0.2 * diam), 0.0])
        limits = recp.threadpool_limits(recp.THREADS) if recp.threadpool_limits else None
        try:
            opt = minimize(self._objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                           options=dict(ftol=2.220446049250313e-09, gtol=1e-5, maxiter=200))
            if not np.array_equal(self._last[0], opt.x):                                # q at the returned optimum
                self._objective(opt.x)
        finally:
            if limits is not None:
                limits.restore_original_limits()

        _, s, inner_ok = self._last
        self.intercept = float(opt.x[0])                                                # mu
        self.range, self.sigma = float(np.exp(opt.x[1])), float(np.exp(opt.x[2]))
        self.elbo = float(s.F)
        self.converged = bool(inner_ok and opt.success)
        self.at_bound = bool(any(abs(v - b) < 1e-8 for v, bb in zip(opt.x, bounds) for b in bb))
        self.opt = opt
        self.m = s.m
        self.mu, self.v = self.A @ s.m, s.v                                             # q(u_k) = N(mu_k, v_k)
        self.t_fit = time.perf_counter() - self._t0
        return self

    # ---------------------------------------------------------------- summaries (as RINLA and ReCP)
    def marginals(self):
        """u_k = log(lambda_k / lambda_bar): mean (A m)_k and variance v_k under q."""
        return self.mu, self.v

    def rate_interval(self, level=0.95):
        """(lo, median, hi) of lambda_k / lambda_bar under q."""
        half = norm.ppf(0.5 + level / 2) * np.sqrt(self.v)
        return np.exp(self.mu - half), np.exp(self.mu), np.exp(self.mu + half)

    def rate_nodes(self, n_gh=40):
        """Relative-rate nodes exp(u) at Gauss-Hermite points of N(mu_k, v_k), with their weights."""
        x, w = np.polynomial.hermite_e.hermegauss(n_gh)
        return np.exp(self.mu[:, None] + np.sqrt(self.v)[:, None] * x[None, :]), w / w.sum()

    def predictive_logpmf(self, y_new, scale=1.0):
        """log p(y_new_k),  y_new_k ~ Pois(scale e_k r_k)."""
        R, w = self.rate_nodes()
        return predictive.logpmf(np.ravel(y_new), scale * self.e[:, None] * R, w)

    def predictive_interval(self, level=0.95, scale=1.0):
        """Central predictive interval (lo, hi) for new counts."""
        R, w = self.rate_nodes()
        return predictive.interval(level, scale * self.e[:, None] * R, w)

    def predictive_pit(self, y_new, scale=1.0, seed=0):
        """Randomised PIT values of y_new (uniform if calibrated)."""
        R, w = self.rate_nodes()
        return predictive.pit(np.ravel(y_new), scale * self.e[:, None] * R, w, np.random.default_rng(seed))
