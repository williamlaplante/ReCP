"""SVGP baseline: the binned LGCP fitted by sparse variational inference (Hensman et al. 2015), with GPyTorch.

Model:  y_k ~ Pois(e_k exp(f_k)),  f ~ GP(m, s^2 Matern_{3/2}(l)),  f_k = f(centre of bin k),
        e_k = lambda_bar |S_k| as for the other methods (data.exposure), so that exp(f_k) is the relative rate r_k.
        The SPDE prior of R-INLA and DFD-CP is Matern with nu = 1; GPyTorch has nu in {1/2, 3/2, 5/2}, so nu = 3/2.
q:      q(u) = N(m_u, S) on the function values u at a fixed regular grid of inducing points, n_ind (default 32) along the
        longer side of the window and the same spacing along the other (32 x 32 on a square; 17 Nov 2026) (whitened,
        GPyTorch's VariationalStrategy); m, s, l chosen by maximising the ELBO with the variational parameters.
ELBO:   sum_k E_q[log Pois(y_k; e_k exp f_k)] - KL(q(u) || p(u)), with the expectation in closed form,
        y_k (mu_k + log e_k) - e_k exp(mu_k + v_k / 2) - log y_k!,  q(f_k) = N(mu_k, v_k).
Fit:    natural gradients for q (gpytorch.optim.NGD on a TrilNaturalVariationalDistribution; Salimbeni et al. 2018)
        and Adam for (m, s, l), full batch (all K bins), until the ELBO changes by less than tol (relative) over
        `window` iterations, or max_iter iterations, or 95% of `timeout` seconds (anytime: the fit then uses the current
        iterate and sets hit_budget, 17 Nov 2026; before, it raised TimeoutError).  Cholesky for every M (no CG).  Float64, one thread.
        (15 Nov 2026: Adam on the Cholesky factor of S, the first version, had not converged after 3000 iterations
        with 24 x 24 inducing points, and got worse as their number grew.)
Output: q(f_k) = N(mu_k, v_k):  r_k has median exp(mu_k) and quantiles exp(mu_k +- z sqrt(v_k)); the predictive
        distribution of new counts uses 20 Gauss-Hermite nodes over q(f_k).

torch and gpytorch are imported here only, so that the rest of the package does not need them:
    pip install gpytorch
"""
import time

import numpy as np
from scipy.stats import norm

from inference import predictive


class SVGP:
    def __init__(self, bins, n_ind=32, lr=0.02, lr_ngd=0.1, max_iter=2000, tol=1e-6, window=50, seed=0, timeout=None,
                 lengthscale0=0.2, sigma0=1.0):
        self.bins, self.n_ind, self.lr, self.max_iter, self.tol, self.window = bins, n_ind, lr, max_iter, tol, window
        self.lr_ngd = lr_ngd
        self.seed, self.timeout, self.lengthscale0, self.sigma0 = seed, timeout, lengthscale0, sigma0

    def _centres(self):
        x0, x1, y0, y1 = self.bins.extent
        gx = x0 + (np.arange(self.bins.n1) + 0.5) * (x1 - x0) / self.bins.n1
        gy = y0 + (np.arange(self.bins.n2) + 0.5) * (y1 - y0) / self.bins.n2
        X, Y = np.meshgrid(gx, gy, indexing="ij")                  # same order as Bins.index: k = i * n2 + j
        L = max(x1 - x0, y1 - y0)                                   # n_ind points along the longer side, the same
        Z = [np.linspace(a, b, max(2, int(round(self.n_ind * (b - a) / L)))) for a, b in ((x0, x1), (y0, y1))]   # spacing on the other
        ZX, ZY = np.meshgrid(*Z, indexing="ij")
        X, Z = np.stack([X.ravel(), Y.ravel()], 1), np.stack([ZX.ravel(), ZY.ravel()], 1)
        self.unit = max(x1 - x0, y1 - y0)                           # coordinates rescaled so the longer side is 1
        o = np.array([x0, y0])
        return (X - o) / self.unit, (Z - o) / self.unit

    def fit(self, y):
        import torch
        import gpytorch
        from data import exposure

        t0 = time.perf_counter()
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        dt = torch.float64
        y = np.asarray(y, float).ravel()
        self.e = np.asarray(exposure(y, self.bins), float)
        keep = self.e > 0                                          # bins inside the window
        X, Z = self._centres()
        Xt, Zt = torch.tensor(X[keep], dtype=dt), torch.tensor(Z, dtype=dt)
        yt, logyf = torch.tensor(y[keep], dtype=dt), torch.lgamma(torch.tensor(y[keep] + 1, dtype=dt))
        et = torch.tensor(self.e[keep], dtype=dt)

        class GP(gpytorch.models.ApproximateGP):
            def __init__(self, Z):
                q = gpytorch.variational.TrilNaturalVariationalDistribution(Z.shape[0])
                s = gpytorch.variational.VariationalStrategy(self, Z, q, learn_inducing_locations=False)
                super().__init__(s)
                self.mean_module = gpytorch.means.ConstantMean()
                self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=1.5))

            def forward(self, x):
                return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

        self.n_inducing = len(Z)
        model = GP(Zt).to(dt)
        model.covar_module.base_kernel.lengthscale = self.lengthscale0
        model.covar_module.outputscale = self.sigma0 ** 2
        K = len(yt)
        opt_q = gpytorch.optim.NGD(model.variational_parameters(), num_data=K, lr=self.lr_ngd)
        opt_h = torch.optim.Adam(model.hyperparameters(), lr=self.lr)

        def elbo():
            q = model(Xt)
            mu, v = q.mean, q.variance
            ell = yt * (mu + torch.log(et)) - et * torch.exp(mu + v / 2) - logyf
            return ell.sum() - model.variational_strategy.kl_divergence()

        model.train()
        trace, self.converged, self.hit_budget = [], False, False
        chol = gpytorch.settings.max_cholesky_size(10 ** 6)                   # Cholesky, never CG / Lanczos
        for it in range(self.max_iter):
            opt_q.zero_grad()
            opt_h.zero_grad()
            with chol:
                loss = -elbo() / K                                         # NGD expects the ELBO per data point
            loss.backward()
            opt_q.step()
            opt_h.step()
            trace.append(-loss.item() * K)
            if not np.isfinite(trace[-1]):
                raise FloatingPointError("SVGP: ELBO not finite")
            if it >= self.window and abs(trace[-1] - trace[-1 - self.window]) < self.tol * abs(trace[-1]):
                self.converged = True
                break
            if self.timeout is not None and time.perf_counter() - t0 > 0.95 * self.timeout:
                self.hit_budget = True                                  # anytime: stop at the budget and use the
                break                                                   # current iterate (17 Nov 2026)
        self.n_iter, self.elbo = it + 1, trace[-1]

        model.eval()
        with torch.no_grad(), chol:
            q = model(Xt)
            mu, v = np.zeros(len(y)), np.ones(len(y))                  # bins outside the window: placeholders
            mu[keep], v[keep] = q.mean.numpy(), q.variance.clamp_min(0).numpy()
        self.mu, self.v = mu, v
        ell = model.covar_module.base_kernel.lengthscale.item()
        self.range = np.sqrt(8 * 1.5) * ell * self.unit           # distance at which the correlation is about 0.1
        self.sigma = float(np.sqrt(model.covar_module.outputscale.item()))
        self.t_fit = time.perf_counter() - t0
        return self

    def rate_interval(self, level=0.95):
        """(lo, median, hi) of r_k = lambda_k / lambda_bar under q."""
        z = norm.ppf(0.5 + level / 2)
        s = np.sqrt(self.v)
        return np.exp(self.mu - z * s), np.exp(self.mu), np.exp(self.mu + z * s)

    def rate_nodes(self, n=20):
        """Gauss-Hermite nodes exp(mu_k + sqrt(2 v_k) x_j) and weights w_j / sqrt(pi) (see inference/predictive.py)."""
        x, w = np.polynomial.hermite.hermgauss(n)
        return np.exp(self.mu[:, None] + np.sqrt(2 * self.v)[:, None] * x[None, :]), w / np.sqrt(np.pi)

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
