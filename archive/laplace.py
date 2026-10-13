"""Laplace-CP (INLA-style): exact Poisson likelihood  y_k ~ Pois(e_k r(z_k)),  Gaussian approximation at the mode.
Tuning: Laplace marginal likelihood (INLA empirical Bayes).
Newton: Fisher scoring with backtracking line search, warm-started from the previous mode during tuning.
link="log": LGCP.   link="inv": inverse-intensity model with the exact likelihood."""
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve

from inference.base import CoxInference, poisson_logpmf

# r(z), r'(z) for each link
R = {"log": (jnp.exp, jnp.exp), "inv": (lambda z: 1 / z, lambda z: -1 / z**2)}


class LaplaceCP(CoxInference):

    def __init__(self, basis, bins, link="log", m_quad=2, tol=1e-6, max_iter=100):
        super().__init__(basis, bins, m_quad)
        self.link_name = link
        self.prior_mean = 0.0 if link == "log" else 1.0
        self.tol, self.max_iter = tol, max_iter
        self._logdetQ0 = {}                              # cache: (kappa, rho) -> log|Q_t ⊗ Q0|

    def fit(self, y, alphas, kappas, rhos=(0.0,)):
        self._warm = None                                # no warm start across datasets
        return super().fit(y, alphas, kappas, rhos)

    def _grad_weight(self, th):
        """g_k = r'(z_k)(y_k / r(z_k) - e_k),  Fisher weight W_k = e_k r'(z_k)^2 / r(z_k),  z = A th."""
        r, dr = R[self.link_name]
        z = self.At @ th
        return dr(z) * (self.y / r(z) - self.e), self.e * dr(z) ** 2 / r(z)

    def _log_post(self, th, Q, mu):
        """log p(y | th) - 1/2 (th - mu)^T Q (th - mu)   (-inf if z <= 0 for the inverse link)."""
        z = self.At @ th
        if self.link_name == "inv" and jnp.min(z) <= 0:
            return -jnp.inf
        d = th - mu
        return jnp.sum(poisson_logpmf(self.y, self.e * R[self.link_name][0](z))) - 0.5 * d @ Q @ d

    def score(self, alpha, kappa, rho=0.0):
        """log p(y | psi) ≈ log p(y | m) - 1/2 (m-mu)^T Q (m-mu) + 1/2 log|Q| - 1/2 log|P|   (Laplace)."""
        self.solve(alpha, kappa, rho)
        Q = self._prior_Q(alpha, kappa, rho)
        lp = self._log_post(self.m, Q, jnp.full(Q.shape[0], self.prior_mean))
        if (kappa, rho) not in self._logdetQ0:
            self._logdetQ0[(kappa, rho)] = jnp.linalg.slogdet(self._prior_Q(1.0, kappa, rho))[1]
        logdet_Q = Q.shape[0] * jnp.log(alpha) + self._logdetQ0[(kappa, rho)]
        logdet_P = 2 * jnp.sum(jnp.log(jnp.diag(self.L)))
        return float(lp + 0.5 * logdet_Q - 0.5 * logdet_P)

    def solve(self, alpha=None, kappa=None, rho=None, warm=True):
        """Newton to the mode, then Gaussian approximation. warm=True starts from the previous mode (as INLA does)."""
        Q = self._prior_Q(*self._hyper(alpha, kappa, rho))
        mu = jnp.full(Q.shape[0], self.prior_mean)
        th = self._warm if (warm and getattr(self, "_warm", None) is not None) else mu
        obj = self._log_post(th, Q, mu)

        for self.newton_iters in range(1, self.max_iter + 1):
            g, W = self._grad_weight(th)
            L = jnp.linalg.cholesky(Q + self._AtDA(W))
            step = cho_solve((L, True), self.At.T @ g - Q @ (th - mu))

            # backtracking line search on the log posterior
            t = 1.0
            while t > 1e-4:
                new = self._log_post(th + t * step, Q, mu)
                if new >= obj:
                    break
                t /= 2
            th, obj = th + t * step, new
            if jnp.max(jnp.abs(t * step)) < self.tol:
                break

        # Gaussian approximation at the mode
        _, W = self._grad_weight(th)
        self.m, self._warm = th, th
        self.P = Q + self._AtDA(W)
        self.L = jnp.linalg.cholesky(self.P)
        return self