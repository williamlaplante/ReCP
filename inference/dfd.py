"""DFD-CP v3.3: Cox process with a Gaussian field on the offset inverse relative intensity, DFD generalised posterior.
(v1, plug-in weights with two solves, is archived in archive/dfd_v1.py; v2.4, plug-in tuning score and variances
from 500 perturb-and-solve draws, in archive/dfd_v2_4.py.  v3.0 = v3.1 with exact variances by SelInv as default.
v3.2 = v3.1 with the tuning objectives summed over bins rather than averaged, so that L-BFGS-B does not stop early.
v3.3 = v3.2 with L-BFGS-B stopped at a relative reduction of the objective of 1e-7 (FTOL; scipy's default is 2.2e-9).)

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
            Maximise  S(psi) + log pi(psi),  psi = (log range, log sigma[, atanh rho]),  pi = PC priors on (range, sigma)
            as in R-INLA, with S the held-out PREDICTIVE log score (v3.0), i.e. the NLPD reported, on the tuning split:
                S(psi) = sum_k log p(y_te_k | y_tr, psi),
                p(y_te_k | y_tr, psi) = (1/J) sum_j Pois(y_te_k | (1-q) e_k r(z_kj)),   r(z) = 1/z - c,
            z_kj = the J = 15 midpoint quantiles of N(zbar_k, v_k) truncated to (0, 1/c], posterior of z_k given y_tr
            (expected counts q e_k).  v_k from n_tune = 30 perturb-and-solve draws, fixed during the tuning (so S is
            smooth in psi), block Rao-Blackwellised over the 4 nodes of bin k's cell (Siden et al. 2018).
            L-BFGS-B with the exact gradient of S by the adjoint method (mean and variance parts).
            Started at the optimum of the plug-in score  S_plug = sum_k Y'_k log L'_k - L'_k,  Y'_k = y_te_k + c (1-q) e_k,
            L'_k = (1-q) e_k / zbar_k  (cheap; v2.4's tuning score), itself started at sigma = 0.5 (default);
            sigma0 = (0.5, 2.0) also starts at sigma = 2 and keeps the better optimum (used for the point patterns,
            experiments/E2).  range >= half the node spacing.  score="plug-in" gives v2.4's tuning (no time dimension
            needed for "predictive": T = 1 only; T > 1 uses the plug-in score).
Spread:     theta_s = P^{-1} (b + R eps_1 + A^T (sqrt(tau) ⊙ eps_2)) ~ N(m, P^{-1}),  Q = R R^T  (perturb-and-solve),
            n_samples = 250 draws (v3.1; 500 in v2.4).  Optional (variances="exact"): exact v_k = a_k^T P^{-1} a_k by
            selected inversion (SelInv, `selinv` package) with the ordering of the fit's CHOLMOD factor; not the default,
            since intermittent native crashes were seen with it (29 Oct 2026).
            Intervals from the marginal of z_k truncated to (0, 1/c] (closed-form quantiles), mapped by r = 1/z - c.
Numerics:   everything sparse; every solve is one sparse Cholesky (CHOLMOD via scikit-sparse); for T = 1, Q and P are
            assembled on one fixed sparsity pattern (that of C + G + H + A^T A).  Requires scikit-sparse (selinv and
            numba only for variances="exact").  Without scikit-sparse, importing this module raises an error, unless
            DFDCP_ALLOW_SUPERLU=1 is set: then SciPy's SuperLU is used, with a warning (slower; do not report those times).
"""
import os
import time
import warnings
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri, xlogy, gammaln, logsumexp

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

try:
    import selinv as _selinv                                   # optional: exact variances (variances="exact")
except ImportError:
    _selinv = None

try:
    from numba import njit
except ImportError:
    njit = None

Z_MIN = 1e-3           # floor on z in the tuning score (z <= 0 can occur before truncation)
R_MIN = 1e-6           # floor on the relative rate in the outputs (r = 0 at the bound z = 1/c)
FTOL = 1e-7            # L-BFGS-B stops when the relative reduction of the tuning objective falls below this (v3.3)


class _Solver:
    """b -> P^{-1} b  (b of shape (p,) or (p, k)).  .perm: the fill-reducing ordering of the CHOLMOD factor (None for
    SuperLU), read only when asked for (variances="exact"): reading it leaks the whole factor in scikit-sparse, about
    21 MB per factorisation at 128 x 128, which got the E1 runs killed for memory (claude-tests/test26_leak.py)."""

    def __init__(self, solve, f=None):
        self._solve, self._f = solve, f

    def __call__(self, b):
        return np.asarray(self._solve(b)).reshape(np.shape(b))

    @property
    def perm(self):
        if self._f is None:
            return None
        return np.array(self._f.perm if hasattr(self._f, "perm") else self._f.P(), dtype=np.int32)


def factor(P):
    """Sparse Cholesky of the SPD matrix P.  Returns the solver b -> P^{-1} b  (with .perm: CHOLMOD's ordering)."""
    P = sp.csc_matrix(P)
    if cholmod is None:
        lu = spla.splu(P, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        return _Solver(lu.solve)
    f = cholmod(P)
    return _Solver(f.solve if hasattr(f, "solve") else f, f)


# ---------------------------------------------------------------- exact variances by selected inversion
def _find(indptr, indices, col, row):
    """Position of entry (row, col) in a CSC pattern with sorted rows (-1 if absent)."""
    lo, hi = indptr[col], indptr[col + 1]
    while lo < hi:
        mid = (lo + hi) // 2
        r = indices[mid]
        if r < row:
            lo = mid + 1
        elif r > row:
            hi = mid
        else:
            return mid
    return -1


def _block_quadratic_forms(indptr, indices, Z, nodes, w):
    """v_k = sum_ab w_ka w_kb S[nodes_ka, nodes_kb], S symmetric stored (one or both triangles) as CSC (indptr, indices, Z);
    nan if an entry is missing."""
    K, b = nodes.shape
    v = np.zeros(K)
    for k in range(K):
        s = 0.0
        for a in range(b):
            for c in range(b):
                i, j = nodes[k, a], nodes[k, c]
                pos = _find(indptr, indices, j, i)
                if pos < 0:
                    pos = _find(indptr, indices, i, j)
                if pos < 0:
                    s = np.nan
                else:
                    s += w[k, a] * w[k, c] * Z[pos]
        v[k] = s
    return v


if njit is not None:
    _find = njit(cache=True)(_find)
    _block_quadratic_forms = njit(cache=True)(_block_quadratic_forms)


def exact_variances(P, A, perm):
    """v_k = a_k^T P^{-1} a_k for every row of A (all rows with the same number of nonzeros), exactly:
    SelInv gives P^{-1} on the pattern of its factor (which contains every block P^{-1}[B_k, B_k], B_k = nodes of row k),
    with the fill-reducing ordering perm."""
    X = sp.tril(P, format="csc")                                                    # selinv reads the lower triangle
    _, Ainv, iperm = _selinv.selinvfull(X, np.array(perm, dtype=np.int32, order="C", copy=True))
    S = Ainv if sp.issparse(Ainv) and Ainv.format == "csc" else sp.csc_matrix(Ainv)
    if not S.has_sorted_indices:
        S.sort_indices()
    A = sp.csr_matrix(A)
    A.eliminate_zeros()
    A.sort_indices()
    b = np.diff(A.indptr)
    assert np.all(b == b[0]), "every bin must touch the same number of nodes"
    nodes = np.asarray(iperm, dtype=np.int64)[A.indices.reshape(-1, b[0])]        # iperm[i]: permuted position of i
    if njit is not None:
        v = _block_quadratic_forms(S.indptr.astype(np.int64), S.indices.astype(np.int64), S.data, nodes,
                                   A.data.reshape(-1, b[0]))
    else:                                                                           # vectorised fallback
        p = S.shape[0]
        keys = np.repeat(np.arange(p, dtype=np.int64), np.diff(S.indptr)) * p + S.indices
        i, j = nodes[:, :, None], nodes[:, None, :]
        vals = np.full(i.shape[:1] + (b[0], b[0]), np.nan)
        for q in (j * p + i, i * p + j):
            pos = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
            hit = (keys[pos] == q) & np.isnan(vals)
            vals[hit] = S.data[pos[hit]]
        w = A.data.reshape(-1, b[0])
        v = np.einsum("ka,kab,kb->k", w, vals, w)
    if not np.all(np.isfinite(v)):
        raise RuntimeError(f"selinv: {np.sum(~np.isfinite(v))} bins have entries outside the selected pattern")
    return v


# ---------------------------------------------------------------- predictive tuning score: helpers
PHI = lambda x: np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def gather_blocks(M, idx):
    """M[idx_k, idx_k] for every row k of idx (K, b): (K, b, b) array (0 where M has no entry)."""
    M = sp.csr_matrix(M)
    M.sum_duplicates()
    M.sort_indices()
    p = M.shape[0]
    keys = np.repeat(np.arange(p, dtype=np.int64), np.diff(M.indptr)) * p + M.indices.astype(np.int64)
    q = idx[:, :, None].astype(np.int64) * p + idx[:, None, :]
    pos = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
    return np.where(keys[pos] == q, M.data[pos], 0.0)


def truncated_quantiles(zbar, v, hi, J):
    """J midpoint quantiles z (K, J) of N(zbar, v) truncated to (0, hi] (hi may be inf), and dz/dzbar, dz/dv
    (0 where the quantile is clipped)."""
    s = np.sqrt(v)[:, None]
    zb = zbar[:, None]
    p = ((np.arange(J) + 0.5) / J)[None, :]
    a = -zb / s
    Fa, pa = ndtr(a), PHI(a)
    if np.isfinite(hi):
        b = (hi - zb) / s
        Fb, pb, bpb = ndtr(b), PHI(b), b * PHI(b)
    else:
        Fb, pb, bpb = np.ones_like(a), np.zeros_like(a), np.zeros_like(a)
    u = Fa + p * (Fb - Fa)
    uc = np.clip(u, 1e-15, 1 - 1e-15)
    t = ndtri(uc)
    z = zb + s * t
    zc = np.clip(z, 1e-12, hi)
    ok = (u == uc) & (z == zc)
    pt = PHI(t)
    du_dzbar = -((1 - p) * pa + p * pb) / s
    du_ds = -((1 - p) * pa * a + p * bpb) / s
    dz_dzbar = np.where(ok, 1 + s * du_dzbar / pt, 0.0)
    dz_dv = np.where(ok, (t + s * du_ds / pt) / (2 * s), 0.0)
    return zc, dz_dzbar, dz_dv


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
    version = "v3.3"

    def __init__(self, basis, bins, q=0.8, n_splits=1, seed=0, n_samples=250,
                 prior_range=(0.05, 0.05), prior_sigma=(2.0, 0.05), c="typical", mu0=None, m_quad=2,
                 score="predictive", n_tune=30, n_q_tune=15, variances="draws"):
        """q: thinning probability (train fraction).  n_splits: thinning splits averaged in the score.
        c: link offset, "typical" (typical relative intensity on blocks of bins, set in fit; see typical_rate)
           or a number >= 0 (0 = plain inverse link).
        mu0: prior mean of z (None: 1 / (1 + c), the value at flat intensity).
        prior_range = (r0, a): P(range < r0) = a.  prior_sigma = (s0, a): P(sigma > s0) = a  (R-INLA's defaults here).
        n_samples: perturb-and-solve draws for the posterior spread (variances="draws").
        variances: "draws" (default, n_samples perturb-and-solve draws) or "exact" (selected inversion with the
        `selinv` package; not the default: intermittent native crashes were seen with it, 29 Oct 2026).
        score: tuning score, "predictive" (v3.0) or "plug-in" (v2.4).  n_tune, n_q_tune: draws and quantiles in the
        predictive score."""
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

        # Tuning score
        assert score in ("predictive", "plug-in") and variances in ("draws", "exact")
        self.score_kind, self.n_tune, self.n_q_tune = score, n_tune, n_q_tune
        if variances == "exact" and _selinv is None:
            raise ImportError("variances='exact' needs the selinv package (see RUNNING.md)")
        self.variances = variances

        # Fixed sparsity pattern for Q and P (T = 1): that of C + G + H + A^T A;  Q = alpha (kappa^4 C + 2 kappa^2 G + H)
        # is a combination of three fixed value arrays on it, and A^T diag(tau) A is put on it once per data set.
        p = self.C.shape[0]
        U = sp.csc_matrix(abs(self.C) + abs(self.G) + abs(self.H) + abs(self.A.T @ self.A))
        U.sum_duplicates()
        U.sort_indices()
        self._U = (U.indptr, U.indices)
        self._keys = np.repeat(np.arange(p, dtype=np.int64), np.diff(U.indptr)) * p + U.indices
        self._Cd, self._Gd, self._Hd = (self._on_pattern(M) for M in (self.C, self.G, self.H))
        self._tau = self._Wd = None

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

    def _on_pattern(self, X):
        """Values of the sparse matrix X on the fixed pattern (0 where X has no entry)."""
        X = sp.csc_matrix(X)
        X.sum_duplicates()
        X.sort_indices()
        p = X.shape[0]
        k = np.repeat(np.arange(p, dtype=np.int64), np.diff(X.indptr)) * p + X.indices
        pos = np.searchsorted(self._keys, k)
        assert np.all(self._keys[pos] == k), "entry outside the fixed pattern"
        out = np.zeros(len(self._keys))
        out[pos] = X.data
        return out

    def _matrix(self, data):
        return sp.csc_matrix((data, self._U[1], self._U[0]), shape=(self.C.shape[0],) * 2)

    def prior(self, psi):
        """Q = Q_t(rho) ⊗ alpha Q0(kappa)  and  [dQ / dpsi_j]."""
        alpha, kappa, rho = self.hyper(psi)
        if self.T == 1:                                                        # on the fixed pattern
            Qd = alpha * (kappa**4 * self._Cd + 2 * kappa**2 * self._Gd + self._Hd)
            self._Qd = Qd
            return self._matrix(Qd), [self._matrix(2 * alpha * (self._Hd - kappa**4 * self._Cd)), self._matrix(-2 * Qd)]
        Q0 = kappa**4 * self.C + 2 * kappa**2 * self.G + self.H
        dQ0 = 2 * (self.H - kappa**4 * self.C)                                 # d(Q0 / alpha-scale) / d log range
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
        if self.T == 1:                                                        # on the fixed pattern
            if self._tau is None or not np.array_equal(tau, self._tau):       # once per data set
                self._tau = tau.copy()
                self._Wd = self._on_pattern(A.T @ sp.diags(tau) @ A)
            P = self._matrix(self._Qd + self._Wd)
        else:
            P = Q + A.T @ sp.diags(tau) @ A
        solve = factor(P)
        return SimpleNamespace(m=solve(b), b=b, tau=tau, beta=beta, solve=solve, P=P)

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

    def _bounds(self):
        x0, x1, y0, y1 = self.bins.extent
        diam = np.hypot(x1 - x0, y1 - y0)
        h = max(x1 - x0, y1 - y0) / (max(self.basis.shape) - 1)                 # node spacing
        bounds = [(np.log(0.5 * h), np.log(10 * diam)), (np.log(0.01), np.log(10.0))]   # range >= half a node spacing
        return diam, bounds + ([(-3.0, 3.0)] if self.T > 1 else [])

    def tune(self, Y_tr, Y_te, range0=None, sigma0=(0.5,), rho0=0.5):
        """Stage 1: L-BFGS-B on the plug-in score (minimising -(S_plug + log pi)) from each starting sigma in sigma0,
        keeping the best.  Stage 2 (score="predictive", T = 1, one split): L-BFGS-B on the predictive score from the
        stage-1 optimum.
        The objectives are sums over bins, not averages (v3.2): L-BFGS-B stops when the projected gradient falls below
        an absolute tolerance (1e-5), and per-bin averages made the gradient so small on flat stretches of the score
        that it stopped far from the optimum (BCI, 125,000 bins: stage 1 stopped at a range of 73 m instead of 10 m).
        L-BFGS-B stops when the relative reduction of the objective falls below FTOL = 1e-7 (v3.3): scipy's default,
        2.2e-9, gave the same solutions on BCI and on LGCP simulations at up to 2.4 times the cost (claude-tests/test30)."""
        diam, bounds = self._bounds()
        psi0 = [np.log(0.2 * diam if range0 is None else range0), 0.0] + ([np.arctanh(rho0)] if self.T > 1 else [])

        def fun(psi):
            S, dS = self.score(psi, Y_tr, Y_te)
            lp, dlp = self.log_prior(psi)
            return -(S + lp), -(dS + dlp)

        best = None
        for s0 in np.atleast_1d(sigma0):
            psi0[1] = np.log(s0)
            opt = minimize(fun, np.array(psi0), jac=True, method="L-BFGS-B", bounds=bounds, options=dict(ftol=FTOL))
            if best is None or opt.fun < best.fun:
                best = opt
        self.opt_plugin = self.opt = best
        if self.score_kind == "plug-in" or self.T > 1 or Y_tr.shape[0] > 1:
            return best.x

        self._predictive_setup(Y_tr[0], Y_te[0])

        def fun_pred(psi):
            S, dS = self.predictive_score(psi)
            lp, dlp = self.log_prior(psi)
            return -(S + lp), -(dS + dlp)

        self.opt = minimize(fun_pred, best.x, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(ftol=FTOL))
        return self.opt.x

    # ---------------------------------------------------------------- predictive tuning score
    def z_hi(self):
        """Upper truncation point of z (r >= 0):  1/c  (inf for c = 0)."""
        return 1 / self.c if self.c > 0 else np.inf

    def drate(self, z):
        """d r / d z for r = link(z) (0 where the floor R_MIN is active)."""
        return np.where(1.0 / z - self.c > R_MIN, -1.0 / z**2, 0.0)

    def _predictive_setup(self, y_tr, y_te):
        """Everything in the predictive score that does not depend on psi (T = 1, one split)."""
        A = sp.csr_matrix(self.At)
        A.eliminate_zeros()
        A.sort_indices()
        assert np.all(np.diff(A.indptr) == 4), "each bin should touch exactly the 4 nodes of its cell"
        self._idx, self._aw = A.indices.reshape(-1, 4), A.data.reshape(-1, 4)
        self._y_te = y_te
        self._e_tr, self._e_te = self.q * self.e, (1 - self.q) * self.e
        self._obs = self._e_te > 0
        self._lgam = gammaln(y_te + 1)
        tau, nu, _ = self.sites(y_tr, self._e_tr)
        self._Wd_tr = self._on_pattern(A.T @ sp.diags(tau) @ A)
        self._Atnu = A.T @ nu
        W = self._matrix(self._Wd_tr)
        self._blocks = {name: gather_blocks(M, self._idx) for name, M in
                        [("C", self.C), ("G", self.G), ("H", self.H), ("W", W)]}
        rng = np.random.default_rng(self.seed + 2)                             # fixed draws for the whole tuning
        eps1 = rng.standard_normal((self.C.shape[0], self.n_tune))
        eps2 = rng.standard_normal((A.shape[0], self.n_tune))
        self._CE = self.C @ (self.C_isqrt @ eps1)                              # R eps1 = sqrt(alpha) (kappa^2 CE + GE)
        self._GE = self.G @ (self.C_isqrt @ eps1)
        self._N2 = A.T @ (np.sqrt(tau)[:, None] * eps2)                        # A^T sqrt(tau) eps2
        self._Acsr = A

    def predictive_score(self, psi):
        """S(psi) = sum_k log (1/J) sum_j Pois(y_te_k | (1-q) e_k r(z_kj)) and its exact gradient (adjoint method;
        variances block Rao-Blackwellised from the fixed draws)."""
        A, n, Bk, J = self._Acsr, self.n_tune, self._blocks, self.n_q_tune
        alpha, kappa, _ = self.hyper(psi)
        Qd = alpha * (kappa**4 * self._Cd + 2 * kappa**2 * self._Gd + self._Hd)
        Q = self._matrix(Qd)
        dQ = [self._matrix(2 * alpha * (self._Hd - kappa**4 * self._Cd)), self._matrix(-2 * Qd)]
        QBB = alpha * (kappa**4 * Bk["C"] + 2 * kappa**2 * Bk["G"] + Bk["H"])
        dQBB = [2 * alpha * (Bk["H"] - kappa**4 * Bk["C"]), -2 * QBB]
        PBB = QBB + Bk["W"]

        # posterior mean and draws (one factorisation)
        solve = factor(self._matrix(Qd + self._Wd_tr))
        mu = np.full(Q.shape[0], self.mu0)
        m = solve(Q @ mu + self._Atnu)
        zbar = A @ m
        Reps = np.sqrt(alpha) * (kappa**2 * self._CE + self._GE)
        dReps = [Reps - 2 * np.sqrt(alpha) * kappa**2 * self._CE, -Reps]
        r = Reps + self._N2                                                    # r_s = P delta_s
        delta = solve(r)
        Ad = A @ delta

        # block Rao-Blackwellised variances:  Var z_k = a_B^T P_BB^{-1} a_B + Var(E[z_k | theta_{-B}])
        g = np.linalg.solve(PBB, self._aw[:, :, None])[:, :, 0]
        gather = lambda X, l: X[self._idx[:, l], :]
        cdev = Ad - sum(g[:, l, None] * gather(r, l) for l in range(4))
        v = (self._aw * g).sum(axis=1) + (cdev**2).mean(axis=1)

        # quadrature over the truncated marginal
        z, dz_dzbar, dz_dv = truncated_quantiles(zbar, v, self.z_hi(), J)
        rate = self.link(z)
        mu_ = self._e_te[:, None] * rate
        y = self._y_te[:, None]
        lp = xlogy(y, mu_) - mu_ - self._lgam[:, None]
        f = np.where(self._obs, logsumexp(lp, axis=1) - np.log(J), 0.0)
        S = f.sum()
        w = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
        with np.errstate(divide="ignore", invalid="ignore"):
            df_dmu = np.where(self._obs[:, None], w * (y / mu_ - 1), 0.0)
        df_dz = df_dmu * self._e_te[:, None] * self.drate(z)
        g_zbar, g_v = (df_dz * dz_dzbar).sum(axis=1), (df_dz * dz_dv).sum(axis=1)

        # gradient: mean part
        lam0 = solve(A.T @ g_zbar)
        grad = np.array([lam0 @ (D @ (mu - m)) for D in dQ])
        # gradient: variance part
        u = (2.0 / n) * g_v[:, None] * cdev
        lam = solve(A.T @ u)
        q = np.stack([(u * gather(r, l)).sum(axis=1) for l in range(4)], axis=1)
        tq = np.linalg.solve(PBB, q[:, :, None])[:, :, 0]
        for j in range(2):
            t0 = -np.einsum("k,ka,kab,kb->", g_v, g, dQBB[j], g)
            ta = (lam * dReps[j]).sum() - (lam * (dQ[j] @ delta)).sum()
            tb = np.einsum("ka,kab,kb->", g, dQBB[j], tq)
            tc = -sum((g[:, l, None] * u * gather(dReps[j], l)).sum() for l in range(4))
            grad[j] += t0 + ta + tb + tc
        return S, grad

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
        """Var(z_k): perturb-and-solve draws (default), or exact by selected inversion (variances="exact")."""
        if self.variances == "exact" and s.solve.perm is not None:
            return exact_variances(s.P, self.At, s.solve.perm)
        return self.spread_draws(s, batch)

    def spread_draws(self, s, batch=100):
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
