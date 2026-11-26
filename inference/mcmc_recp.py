"""Exact-Bayes reference for ReCP: the posterior of the ReCP model with the Poisson likelihood in place of the
generalised-Bayes loss, sampled by Hamiltonian Monte Carlo, with the prior, offsets and hyperparameters fixed at those
of a fitted DFDCP (ReCP-GB).  ReCP-GB vs this sampler isolates the cost of the loss, as R-INLA vs LGCPMCMC isolates
the cost of the Laplace approximation (inference/mcmc.py).

Model:  y_k ~ Pois(Lambda_k),  Lambda_k = e_k (g_k / z_k - c_k),  z = A theta,  theta ~ N(mu, Q^{-1}) truncated to
        0 < z_k <= z_hi for every bin k  (z_hi = 1 with the plug-in offset: r_k = 0 there),
        with A, mu, Q (at the tuned range and sd), c_k, g_k, e_k those of the DFDCP fit f.
        log p(theta | y) = -1/2 (theta - mu)^T Q (theta - mu) + sum_k [y_k log Lambda_k - Lambda_k] + const on the domain.
Sampler: HMC with mass matrix M = P, the precision of the ReCP-GB Gaussian (one sparse factorisation, reused);
        momentum p = R eps1 + A^T (sqrt(tau) eps2) ~ N(0, P) by perturb-and-solve; integration time T ~ U(pi/4, 3 pi/4),
        L = round(T / step) leapfrog steps; step size by dual averaging to acceptance 0.8 during warm-up.
        Constraints: in each position update x -> x + eps M^{-1} p the straight path is reflected off every wall
        a_k^T theta = 0 or z_hi it meets (p -> p - 2 (a_k^T v) / (a_k^T M^{-1} a_k) a_k, v = M^{-1} p), which keeps the
        leapfrog map volume-preserving and reversible (Neal 2011, Sec. 5.5.1; Pakman & Paninski 2014 for the
        truncated-Gaussian case).  The wall at z = 0 (Lambda = inf) is never reached in practice.
        Chains start from a draw of the ReCP-GB Gaussian, pulled towards z = z_hi / 2 until it is inside the domain.
        A step with more than max_bounce reflections (a narrow wedge between near-parallel walls) ends the trajectory as
        a rejection; the criterion is the same for the reversed path, so the chain still targets the posterior.
Diagnostics on z (every bin): split R-hat and ESS (inference/mcmc.py).
Outputs as DFDCP: rate_interval(level), predictive_logpmf(y_new, scale).
"""
import time

import numpy as np

from inference import predictive
from inference.mcmc import split_rhat, ess


class ReCPMCMC:
    def __init__(self, f, n_chains=4, n_warmup=300, n_samples=500, target_accept=0.8, seed=0, timeout=None,
                 max_leapfrog=200, max_bounce=500):
        """f: a fitted DFDCP (T = 1, no covariates)."""
        assert f.T == 1 and not f.n_cov
        self.f = f
        self.n_chains, self.n_warmup, self.n_samples = n_chains, n_warmup, n_samples
        self.target_accept, self.seed, self.timeout, self.max_leapfrog = target_accept, seed, timeout, max_leapfrog
        self.max_bounce = max_bounce

    def _lp_grad(self, x):
        z = self.A @ x
        if np.any(z <= 0) or np.any(z > self.z_hi):
            return -np.inf, None
        d = x - self.mu
        Qd = self.Q @ d
        zo, yo, eo, go, co = z[self.obs], self.yo, self.eo, self.go, self.co
        with np.errstate(divide="ignore", invalid="ignore"):
            Lam = eo * (go / zo - co)
            ll = np.where(yo > 0, yo * np.log(Lam), 0.0) - Lam
            dLam = -eo * go / zo**2
            dz = np.where(yo > 0, yo * dLam / Lam, 0.0) - dLam
        lp = -0.5 * d @ Qd + ll.sum()
        if not np.isfinite(lp):
            return -np.inf, None
        gz = np.zeros(len(z))
        gz[self.obs] = dz
        return lp, -Qd + self.AT @ gz

    def _move(self, x, p, eps):
        """Position update x + eps M^{-1} p along a straight line, reflected off the walls; returns (x, p, n_bounces)."""
        v = self.solve(p)
        left, nb = eps, 0
        z, w = self.A @ x, self.A @ v
        while True:
            with np.errstate(divide="ignore", invalid="ignore"):
                t_lo = np.where(w < 0, -z / w, np.inf)
                t_hi = np.where(w > 0, (self.z_hi - z) / w, np.inf)
            t = np.minimum(t_lo, t_hi)
            t[t <= 1e-14] = np.inf                                              # on the wall it just left
            k = int(np.argmin(t))
            if t[k] >= left:
                return x + left * v, p, nb
            x, z, left = x + t[k] * v, z + t[k] * w, left - t[k]
            ak = self.AT[:, [k]].toarray().ravel()
            h = self.solve(ak)
            coef = 2 * w[k] / (self.A[k] @ h)[0]
            p = p - coef * ak
            v = v - coef * h
            w = self.A @ v
            nb += 1
            if nb > self.max_bounce:                                            # wedge between near-parallel walls:
                return None, None, nb                                           # reject (symmetric under reversal)

    def fit(self):
        t0 = time.time()
        f = self.f
        self.A = f.At.tocsr()
        self.AT = self.A.T.tocsc()
        Q, _ = f.prior(f.psi)
        s = f.solve(f.y, f.e, Q)
        self.Q, self.mu, self.solve = Q.tocsr(), f.prior_mean(Q.shape[0]), s.solve
        self.z_hi = f.z_hi()
        K = self.A.shape[0]
        self.obs = f.e > 0
        cvec = np.broadcast_to(f.c, (K,)) if np.ndim(f.c) == 0 else f.c
        gvec = np.broadcast_to(f.g, (K,)) if np.ndim(f.g) == 0 else f.g
        self.yo, self.eo = f.y[self.obs], f.e[self.obs]
        self.co, self.go = np.asarray(cvec, float)[self.obs], np.asarray(gvec, float)[self.obs]
        R = np.sqrt(f.alpha) * (f.kappa**2 * f.C + f.G) @ f.C_isqrt
        sqrt_tau = np.sqrt(s.tau)
        rng = np.random.default_rng(self.seed)

        def momentum():
            return R @ rng.standard_normal(R.shape[1]) + self.AT @ (sqrt_tau * rng.standard_normal(K))

        centre = np.full(self.A.shape[1], 0.5 * self.z_hi)                      # A 1 = 1: z = z_hi / 2 everywhere
        draws = np.empty((self.n_chains, self.n_samples, K), dtype=np.float32)
        thetas = [] if getattr(self, "keep_theta", False) else None
        accept, steps, n_leap, n_bounce, n_stuck = [], [], 0, 0, 0
        for chain in range(self.n_chains):
            x = s.m + self.solve(momentum())                                    # ReCP-GB Gaussian draw
            for a in np.linspace(0, 1, 101):                                    # pull into the domain
                xa = (1 - a) * x + a * centre
                if np.isfinite(self._lp_grad(xa)[0]):
                    x = xa
                    break
            lp, g = self._lp_grad(x)
            eps, log_eps_bar, H_bar = 0.5, 0.0, 0.0
            mu_da = np.log(10 * eps)
            for it in range(self.n_warmup + self.n_samples):
                if self.timeout is not None and time.time() - t0 > self.timeout:
                    raise TimeoutError(f"ReCP MCMC exceeded {self.timeout:.0f} s")
                p0 = momentum()
                H0 = -lp + 0.5 * p0 @ self.solve(p0)
                L = int(min(self.max_leapfrog, max(1, round(rng.uniform(np.pi / 4, 3 * np.pi / 4) / eps))))
                xn, pn, lpn, gn = x, p0 + 0.5 * eps * g, lp, g
                for l in range(L):
                    xn, pn, nb = self._move(xn, pn, eps)
                    n_bounce += nb
                    if xn is None:
                        lpn, n_stuck = -np.inf, n_stuck + 1
                        break
                    lpn, gn = self._lp_grad(xn)
                    if not np.isfinite(lpn):
                        break
                    if l < L - 1:
                        pn = pn + eps * gn
                n_leap += L
                if np.isfinite(lpn):
                    pn = pn + 0.5 * eps * gn
                    H1 = -lpn + 0.5 * pn @ self.solve(pn)
                    log_a = min(0.0, H0 - H1) if np.isfinite(H1) else -np.inf
                else:
                    log_a = -np.inf
                if np.log(rng.uniform()) < log_a:
                    x, lp, g = xn, lpn, gn
                a = np.exp(log_a)
                if it < self.n_warmup:
                    m = it + 1
                    H_bar = (1 - 1 / (m + 10)) * H_bar + (self.target_accept - a) / (m + 10)
                    log_eps = mu_da - np.sqrt(m) / 0.05 * H_bar
                    log_eps_bar = m**-0.75 * log_eps + (1 - m**-0.75) * log_eps_bar
                    eps = np.exp(log_eps)
                    if it == self.n_warmup - 1:
                        eps = np.exp(log_eps_bar)
                else:
                    accept.append(a)
                    draws[chain, it - self.n_warmup] = self.A @ x
                    if thetas is not None:
                        thetas.append(x.copy())
            steps.append(eps)
        self.draws = draws                                                      # (chains, samples, K) z
        self.theta_draws = None if thetas is None else np.array(thetas)
        self.t_fit = time.time() - t0
        self.step_size, self.accept_rate = float(np.mean(steps)), float(np.mean(accept))
        n_it = self.n_chains * (self.n_warmup + self.n_samples)
        self.n_leapfrog, self.n_bounce, self.n_stuck = n_leap / n_it, n_bounce / n_it, n_stuck
        self.rhat_max, self.ess_min = float(np.max(split_rhat(draws))), float(np.min(ess(draws)))
        self.e = f.e
        return self

    # ---------------------------------------------------------------- summaries (r = link(z), decreasing in z)
    def _z(self):
        return self.draws.reshape(-1, self.draws.shape[-1]).astype(float)       # (S, K)

    def rate_interval(self, level=0.95):
        a = (1 - level) / 2
        z_lo, z_med, z_hi = np.quantile(self._z(), [a, 0.5, 1 - a], axis=0)
        L = lambda z: self.f.link(np.clip(z, 1e-12, None))
        return L(z_hi), L(z_med), L(z_lo)

    def rate_nodes(self):
        R = self.f.link(np.clip(self._z().T, 1e-12, None))                      # (K, S)
        return R, np.full(R.shape[1], 1.0 / R.shape[1])

    def predictive_logpmf(self, y_new, scale=1.0):
        R, w = self.rate_nodes()
        return predictive.logpmf(np.ravel(y_new), scale * self.e[:, None] * R, w)
