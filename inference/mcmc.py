"""MCMC baseline: the posterior of the binned LGCP, sampled by Hamiltonian Monte Carlo with fixed hyperparameters.

Model (the one R-INLA fits, Section 2.2 of the paper):
    y_k ~ Pois(e_k exp(eta_k)),   eta = mu 1 + A theta,   theta ~ N(0, Q^{-1}),   mu flat (R-INLA's default intercept),
    Q = alpha Q0(kappa)  (basis.py: SPDE, nu = 1),  kappa = sqrt(8) / range,  alpha from the marginal sd sigma,
    e_k = lambda_bar |S_k| (data.exposure) and A the bin averages of the basis (data.build_A), as in DFDCP.
eta_k is the log relative intensity of bin k.  The hyperparameters (range, sigma) are fixed, e.g. at R-INLA (eb)'s
estimates for the same data, as in the MCMC of Taylor & Diggle (2014): the chains then sample the exact posterior of
(theta, mu) given them, a reference for the Laplace approximation of R-INLA (eb).

Sampler: HMC on x = (theta, mu) with a constant mass matrix M, the negative Hessian of the log posterior at its mode
(the Laplace precision; mode by Newton's method with backtracking).  Under M the dynamics are close to harmonic with
period 2 pi, so each trajectory uses an integration time T ~ U(pi/4, 3 pi/4) (pi/2 gives independent draws for a
Gaussian), with L = round(T / step) leapfrog steps.
    momentum p ~ N(0, M), drawn without a Cholesky factor as p = (R eps1, 0) + B^T (sqrt(w) eps2), where Q = R R^T,
        R = sqrt(alpha) (kappa^2 C + G) C^{-1/2}, B = [A, 1] (observed bins) and w = e exp(eta) at the mode;
    M^{-1} p by one sparse Cholesky solve (inference.dfd.factor: CHOLMOD);
    step size adapted during warm-up by dual averaging to a target acceptance of 0.8 (Hoffman & Gelman 2014, Alg. 5);
    chains start from an over-dispersed Laplace draw x_hat + 2 M^{-1/2} z.
Diagnostics on eta (every bin): split R-hat (maximum over bins) and effective sample size (minimum over bins),
as in Gelman et al. (2013, BDA3, Sec. 11.4-11.5).
Outputs as DFDCP / RINLA: rate_interval(level), marginals(), predictive_logpmf / predictive_interval.
"""
import time

import numpy as np
import scipy.sparse as sp

from basis import alpha_from_sigma, kappa_from_range
from data import build_A, exposure
from inference import predictive
from inference.dfd import factor


class LGCPMCMC:
    link_name = "log"

    def __init__(self, basis, bins, range_, sigma, n_chains=4, n_warmup=300, n_samples=500, target_accept=0.8,
                 seed=0, m_quad=2, timeout=None, max_leapfrog=200):
        """range_, sigma: fixed Matérn range and marginal sd of the field (same parametrisation as DFDCP and R-INLA).
        n_samples: kept draws per chain, after n_warmup adaptation iterations.  timeout: seconds (TimeoutError)."""
        self.basis, self.bins = basis, bins
        self.range, self.sigma = float(range_), float(sigma)
        self.n_chains, self.n_warmup, self.n_samples = n_chains, n_warmup, n_samples
        self.target_accept, self.seed, self.timeout, self.max_leapfrog = target_accept, seed, timeout, max_leapfrog
        self.A = build_A(basis, bins, m_quad)                                   # (K, p) bin averages
        kappa = kappa_from_range(self.range)
        alpha = alpha_from_sigma(kappa, self.sigma)
        self.Q = (alpha * basis.Q0(kappa)).tocsr()
        cdiag = basis.C.diagonal()
        self.R = (np.sqrt(alpha) * ((kappa**2 * basis.C + basis.G) @ sp.diags(1 / np.sqrt(cdiag)))).tocsr()  # Q = R R^T

    # ---------------------------------------------------------------- log posterior of x = (theta, mu)
    def _setup(self, y):
        self.y = np.asarray(y, float)
        self.e = np.asarray(exposure(self.y, self.bins), float)
        obs = self.e > 0                                                        # bins outside the window: no data
        K, p = self.A.shape
        self.p = p
        self.B_all = sp.hstack([self.A, sp.csr_matrix(np.ones((K, 1)))]).tocsr()   # eta = B x
        self.B = self.B_all[obs]
        self.yo, self.eo = self.y[obs], self.e[obs]
        self.Qx = sp.block_diag([self.Q, sp.csr_matrix((1, 1))]).tocsr()          # flat prior on mu

    def _lp_grad(self, x):
        """log posterior (up to a constant) and its gradient."""
        eta = self.B @ x
        with np.errstate(over="ignore", invalid="ignore"):
            w = self.eo * np.exp(eta)
            Qx = self.Qx @ x
            lp = -0.5 * x @ Qx + self.yo @ eta - w.sum()
            g = -Qx + self.B.T @ (self.yo - w)
        return (lp if np.isfinite(lp) else -np.inf), g

    def _mode(self, tol=1e-10, max_iter=100):
        """Newton's method with backtracking; returns the mode and the negative Hessian there."""
        x = np.zeros(self.p + 1)                                                # eta = 0: relative intensity 1
        lp, g = self._lp_grad(x)
        for _ in range(max_iter):
            w = self.eo * np.exp(self.B @ x)
            H = (self.Qx + self.B.T @ sp.diags(w) @ self.B).tocsc()
            step = factor(H)(g)
            dec = g @ step                                                      # Newton decrement squared
            if dec < tol * max(1.0, abs(lp)):
                break
            t = 1.0
            while True:
                lp_new, g_new = self._lp_grad(x + t * step)
                if lp_new >= lp + 1e-4 * t * dec or t < 1e-10:
                    break
                t /= 2
            x, lp, g = x + t * step, lp_new, g_new
        w = self.eo * np.exp(self.B @ x)
        return x, (self.Qx + self.B.T @ sp.diags(w) @ self.B).tocsc(), w

    # ---------------------------------------------------------------- sampling
    def fit(self, y):
        t0 = time.time()
        self._setup(y)
        x_hat, M, w_hat = self._mode()
        self.t_mode = time.time() - t0
        solve = factor(M)
        sqrt_w = np.sqrt(w_hat)
        rng = np.random.default_rng(self.seed)
        p, K = self.p, self.A.shape[0]

        def momentum():
            """p ~ N(0, M),  M = Qx + B^T diag(w_hat) B."""
            out = self.B.T @ (sqrt_w * rng.standard_normal(len(sqrt_w)))
            out[:p] += self.R @ rng.standard_normal(p)
            return out

        draws = np.empty((self.n_chains, self.n_samples, K), dtype=np.float32)
        accept, steps, n_leap = [], [], 0
        for chain in range(self.n_chains):
            x = x_hat + 2 * solve(momentum())                                   # over-dispersed Laplace draw
            lp, g = self._lp_grad(x)
            eps, log_eps_bar, H_bar = 0.5, 0.0, 0.0                             # dual averaging (Hoffman & Gelman 2014)
            mu_da = np.log(10 * eps)
            for it in range(self.n_warmup + self.n_samples):
                if self.timeout is not None and time.time() - t0 > self.timeout:
                    raise TimeoutError(f"MCMC exceeded {self.timeout:.0f} s")
                p0 = momentum()
                v = solve(p0)
                H0 = -lp + 0.5 * p0 @ v
                L = int(min(self.max_leapfrog, max(1, round(rng.uniform(np.pi / 4, 3 * np.pi / 4) / eps))))
                xn, gn = x, g
                pn = p0 + 0.5 * eps * gn
                for l in range(L):                                              # leapfrog
                    xn = xn + eps * solve(pn)
                    lpn, gn = self._lp_grad(xn)
                    if not np.isfinite(lpn):
                        break
                    if l < L - 1:
                        pn = pn + eps * gn
                n_leap += L
                if np.isfinite(lpn):
                    pn = pn + 0.5 * eps * gn
                    H1 = -lpn + 0.5 * pn @ solve(pn)
                    log_a = min(0.0, H0 - H1) if np.isfinite(H1) else -np.inf
                else:
                    log_a = -np.inf
                if np.log(rng.uniform()) < log_a:
                    x, lp, g = xn, lpn, gn
                a = np.exp(log_a)
                if it < self.n_warmup:                                          # adapt the step size
                    m = it + 1
                    H_bar = (1 - 1 / (m + 10)) * H_bar + (self.target_accept - a) / (m + 10)
                    log_eps = mu_da - np.sqrt(m) / 0.05 * H_bar
                    log_eps_bar = m**-0.75 * log_eps + (1 - m**-0.75) * log_eps_bar
                    eps = np.exp(log_eps)
                    if it == self.n_warmup - 1:
                        eps = np.exp(log_eps_bar)
                else:
                    accept.append(a)
                    draws[chain, it - self.n_warmup] = self.B_all @ x
            steps.append(eps)
        self.draws = draws                                                      # (chains, samples, K) eta
        self.t_fit = time.time() - t0
        self.step_size, self.accept_rate = float(np.mean(steps)), float(np.mean(accept))
        self.n_leapfrog = n_leap / (self.n_chains * (self.n_warmup + self.n_samples))
        self.rhat_max, self.ess_min = float(np.max(split_rhat(draws))), float(np.min(ess(draws)))
        self.x_hat = x_hat
        return self

    # ---------------------------------------------------------------- summaries
    def _eta(self):
        return self.draws.reshape(-1, self.draws.shape[-1])                     # (S, K)

    def marginals(self):
        """eta_k = log(lambda_k / lambda_bar): posterior mean and variance."""
        eta = self._eta().astype(float)
        return eta.mean(axis=0), eta.var(axis=0)

    def rate_interval(self, level=0.95):
        """(lo, median, hi) of lambda_k / lambda_bar: posterior quantiles over the draws."""
        a = (1 - level) / 2
        lo, med, hi = np.quantile(self._eta(), [a, 0.5, 1 - a], axis=0)
        return np.exp(lo), np.exp(med), np.exp(hi)

    def rate_nodes(self):
        """Relative-rate nodes exp(eta) at the draws, with equal weights (see inference/predictive.py)."""
        R = np.exp(self._eta().T.astype(float))                                 # (K, S)
        return R, np.full(R.shape[1], 1.0 / R.shape[1])

    def predictive_logpmf(self, y_new, scale=1.0):
        """log p(y_new_k),  y_new_k ~ Pois(scale e_k r_k)."""
        R, w = self.rate_nodes()
        return predictive.logpmf(np.ravel(y_new), scale * self.e[:, None] * R, w)

    def predictive_interval(self, level=0.95, scale=1.0):
        """Central predictive interval (lo, hi) for new counts."""
        R, w = self.rate_nodes()
        return predictive.interval(level, scale * self.e[:, None] * R, w)


# ---------------------------------------------------------------- convergence diagnostics (BDA3, Sec. 11.4-11.5)
def _split(draws):
    """(m, n, K) -> (2m, n // 2, K): each chain cut in two halves."""
    m, n, K = draws.shape
    h = n // 2
    return np.concatenate([draws[:, :h], draws[:, n - h:]], axis=0).astype(float)


def split_rhat(draws):
    """Split R-hat of each column, (K,)."""
    d = _split(draws)
    m, n, _ = d.shape
    W = d.var(axis=1, ddof=1).mean(axis=0)
    B = n * d.mean(axis=1).var(axis=0, ddof=1)
    var_plus = (n - 1) / n * W + B / n
    return np.sqrt(var_plus / W)


def ess(draws):
    """Effective sample size of each column, (K,): autocorrelations combined over the split chains, summed in pairs
    until the first negative pair (Geyer's initial positive sequence)."""
    d = _split(draws)
    m, n, K = d.shape
    W = d.var(axis=1, ddof=1).mean(axis=0)
    B = n * d.mean(axis=1).var(axis=0, ddof=1)
    var_plus = (n - 1) / n * W + B / n
    x = d - d.mean(axis=1, keepdims=True)
    f = np.fft.rfft(x, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n                   # (m, n, K) biased autocovariances
    rho = 1 - (W - acov.mean(axis=0)) / var_plus                              # (n, K), rho[0] ~ 1
    n_pairs = n // 2
    P = rho[0:2 * n_pairs:2] + rho[1:2 * n_pairs:2]                           # (n_pairs, K)
    keep = np.cumprod(P > 0, axis=0).astype(bool)                             # up to the first negative pair
    tau = -1 + 2 * np.where(keep, P, 0.0).sum(axis=0)
    return m * n / np.maximum(tau, 1e-12)
