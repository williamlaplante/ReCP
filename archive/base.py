"""Shared machinery for grid-based Cox inference.

theta ~ N(mu, Q^{-1}),  Q = Q_t(rho) ⊗ alpha Q0(kappa),  z = A theta,  Lambda_k = e_k link(z_k).
Each method implements `solve` (posterior N(m, P^{-1}) at given hyperparameters) and `score` (tuning criterion).
"""
import itertools

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammaln, logsumexp
from jax.scipy.stats import norm

from data import build_A, exposure
from models import LINKS


def poisson_logpmf(y, Lam):
    return y * jnp.log(Lam) - Lam - gammaln(y + 1)


def ar1_precision(T, rho):
    """Stationary AR(1) precision with unit marginal variance."""
    i = jnp.arange(T)
    d = jnp.where((i == 0) | (i == T - 1), 1.0, 1.0 + rho**2)
    return (jnp.diag(d) - rho * (jnp.eye(T, k=1) + jnp.eye(T, k=-1))) / (1.0 - rho**2)


class CoxInference:
    link_name = None      # "inv" or "log"
    prior_mean = 0.0

    def __init__(self, basis, bins, m_quad=2):
        self.basis, self.bins = basis, bins
        self.A = build_A(basis, bins, m_quad)       # (K, p)
        self._Q0 = {}                                 # cache: kappa -> Q0(kappa)

    def link(self, z):
        return LINKS[self.link_name](z)

    # ---------------------------------------------------------------- per method
    def solve(self, alpha=None, kappa=None, rho=None):
        """Posterior at (alpha, kappa, rho) (default: the fitted values). Sets self.m, self.P, self.L."""
        raise NotImplementedError

    def score(self, alpha, kappa, rho=0.0):
        """Tuning criterion at (alpha, kappa, rho); larger is better."""
        raise NotImplementedError

    # ---------------------------------------------------------------- end-to-end
    def fit(self, y, alphas, kappas, rhos=(0.0,)):
        """Store data -> choose (alpha, kappa, rho) by maximising `score` -> posterior at the best values."""
        y = jnp.atleast_2d(y)
        self.T = y.shape[0]
        self.y = y.ravel()
        self.e = jnp.tile(exposure(y, self.bins), self.T)
        self.At = jnp.kron(jnp.eye(self.T), self.A) if self.T > 1 else self.A
        self._rows = self._nonzeros(np.asarray(self.At))

        grid = itertools.product(alphas, kappas, rhos if self.T > 1 else (0.0,))
        self.scores = {h: self.score(*h) for h in grid}
        self.alpha, self.kappa, self.rho = max(self.scores, key=self.scores.get)
        self.solve()
        return self

    # ---------------------------------------------------------------- outputs
    def marginals(self):
        """z_k ~ N(a_k^T m, a_k^T P^{-1} a_k),  with a_k^T P^{-1} a_k = ||L^{-1} a_k||^2."""
        var = jnp.sum(solve_triangular(self.L, self.At.T, lower=True) ** 2, axis=0)
        return self.At @ self.m, var

    def rate_interval(self, level=0.95):
        """(lo, median, hi) of lambda_k / lambda_bar = link(z_k)."""
        mean, var = self.marginals()
        q = norm.ppf(0.5 + level / 2) * jnp.sqrt(var)
        r1, r2 = self.link(mean - q), self.link(mean + q)
        return tuple(self._unflatten(v) for v in (jnp.minimum(r1, r2), self.link(mean), jnp.maximum(r1, r2)))

    def predictive_logpmf(self, y_new, n_gh=40):
        """log p(y_new_k | y) = log ∫ Pois(y_new_k; e_k link(z)) N(z; mean_k, var_k) dz  (Gauss-Hermite)."""
        mean, var = self.marginals()
        x, w = np.polynomial.hermite_e.hermegauss(n_gh)
        z = mean[:, None] + jnp.sqrt(var)[:, None] * x[None, :]
        lp = poisson_logpmf(jnp.ravel(y_new)[:, None], self.e[:, None] * self.link(z))
        return self._unflatten(logsumexp(lp, b=w / w.sum(), axis=1))

    # ---------------------------------------------------------------- helpers
    def _hyper(self, alpha, kappa, rho):
        return (self.alpha if alpha is None else alpha, self.kappa if kappa is None else kappa,
                self.rho if rho is None else rho)

    def _prior_Q(self, alpha, kappa, rho):
        """Q = Q_t(rho) ⊗ alpha Q0(kappa)."""
        if kappa not in self._Q0:
            self._Q0[kappa] = self.basis.Q0(kappa)
        Qs = alpha * self._Q0[kappa]
        return jnp.kron(ar1_precision(self.T, rho), Qs) if self.T > 1 else Qs

    @staticmethod
    def _nonzeros(A):
        """Column indices (K, r) and values (K, r) of the nonzeros of each row of A."""
        nz = [np.flatnonzero(row) for row in A]
        r = max(len(n) for n in nz)
        c, v = np.zeros((len(A), r), dtype=int), np.zeros((len(A), r))
        for k, n in enumerate(nz):
            c[k, :len(n)], v[k, :len(n)] = n, A[k, n]
        return jnp.asarray(c), jnp.asarray(v)

    def _AtDA(self, d):
        """A^T diag(d) A = sum_k d_k a_k a_k^T, from the nonzeros of each a_k."""
        c, v = self._rows
        p = self.At.shape[1]
        w = d[:, None, None] * v[:, :, None] * v[:, None, :]
        return jax.ops.segment_sum(w.ravel(), (c[:, :, None] * p + c[:, None, :]).ravel(), p * p).reshape(p, p)

    def _unflatten(self, v):
        return v.reshape(self.T, -1) if self.T > 1 else v