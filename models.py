"""Grid-based count models:
    g ~ latent field,   lambda(x, t) = bar_lambda * link(g(x, t)),   Lambda_k(t) = int_{S_k} lambda,   y_k(t) ~ Counts(Lambda_k(t)).
Simulation draws g on a grid `sub` x finer than the bins and integrates by summing fine cells.
All randomness comes from a numpy Generator, e.g.  rng = np.random.default_rng(seed)."""
import numpy as np
from scipy.special import gammaln, logsumexp

from basis import indicator_basis, sample_prior


# ---------------------------------------------------------------- latent fields
class SpatialField:
    """g ~ GP(mean, (alpha Q0(kappa))^{-1}) in space."""
    def __init__(self, alpha, kappa, mean=0.0):
        self.alpha, self.kappa, self.mean = alpha, kappa, mean

    def sample(self, rng, basis):
        return sample_prior(rng, basis, self.mean, self.alpha, self.kappa)            # (p,)


class SpatioTemporalField:
    """Separable AR(1) x SPDE:  g_t = mean + rho (g_{t-1} - mean) + sqrt(1 - rho^2) eps_t,  eps_t ~ GP(0, (alpha Q0)^{-1}).
    Equivalent to precision Q_t(rho) ⊗ alpha Q0(kappa) with stationary marginals."""
    def __init__(self, alpha, kappa, rho, T, mean=0.0):
        self.alpha, self.kappa, self.rho, self.T, self.mean = alpha, kappa, rho, T, mean

    def sample(self, rng, basis):
        eps = [sample_prior(rng, basis, 0.0, self.alpha, self.kappa) for _ in range(self.T)]
        g = [eps[0]]
        for t in range(1, self.T):
            g.append(self.rho * g[-1] + np.sqrt(1 - self.rho**2) * eps[t])
        return self.mean + np.stack(g)                                               # (T, p)


# ---------------------------------------------------------------- links:  lambda / bar_lambda = link(g)
LINKS = {
    "inv": lambda z, eps=0.05: 1.0 / np.maximum(z, eps),
    "log": lambda z: np.exp(z),
}


# ---------------------------------------------------------------- count distributions
class Poisson:
    def sample(self, rng, Lam):
        return rng.poisson(Lam).astype(float)

    def logpmf(self, y, Lam):
        return y * np.log(Lam) - Lam - gammaln(y + 1)

    def ratio(self, y, Lam):
        """p(y-1)/p(y) = y / Lambda."""
        return y / Lam


class NegBin:
    """Mean Lambda, size r:  Var = Lambda + Lambda^2 / r  (overdispersed Poisson)."""
    def __init__(self, r):
        self.r = r

    def sample(self, rng, Lam):
        rate = rng.gamma(self.r, 1.0, np.shape(Lam)) * Lam / self.r                  # gamma-Poisson mixture
        return rng.poisson(rate).astype(float)

    def logpmf(self, y, Lam):
        r = self.r
        return (gammaln(y + r) - gammaln(r) - gammaln(y + 1)
                + r * np.log(r / (r + Lam)) + y * np.log(Lam / (r + Lam)))

    def ratio(self, y, Lam):
        """p(y-1)/p(y) = y (r + Lambda) / ((y + r - 1) Lambda)."""
        return y * (self.r + Lam) / ((y + self.r - 1) * Lam)


class CMP:
    """Conway-Maxwell-Poisson:  p(y) ∝ Lambda^y / (y!)^nu  (nu < 1 over-, nu > 1 under-dispersed; nu = 1 Poisson).
    Here Lambda is the CMP rate parameter (not the mean)."""
    def __init__(self, nu, y_max=500):
        self.nu, self.y_max = nu, y_max

    def _log_probs(self, Lam):
        ys = np.arange(self.y_max + 1.0)
        lp = ys[None] * np.log(Lam)[..., None] - self.nu * gammaln(ys + 1)[None]
        return lp - logsumexp(lp, axis=-1, keepdims=True)                           # truncated normaliser

    def sample(self, rng, Lam):
        lp = self._log_probs(np.ravel(Lam))
        return (lp + rng.gumbel(size=lp.shape)).argmax(axis=-1).astype(float).reshape(np.shape(Lam))   # Gumbel-max

    def logpmf(self, y, Lam):
        lp = self._log_probs(np.ravel(Lam))
        return np.take_along_axis(lp, np.ravel(y).astype(int)[:, None], axis=-1).reshape(np.shape(y))

    def ratio(self, y, Lam):
        """p(y-1)/p(y) = y^nu / Lambda."""
        return y**self.nu / Lam


# ---------------------------------------------------------------- model = field + link + counts
class CountModel:
    def __init__(self, field, link="log", counts=None, sub=3):
        self.field, self.link_name, self.counts, self.sub = field, link, counts or Poisson(), sub

    def link(self, z):
        return LINKS[self.link_name](z)

    def simulate(self, rng, bins, total=2000.0):
        """Returns y, Lambda with shape (K,) for spatial fields or (T, K) for spatio-temporal fields."""
        fine = indicator_basis(self.sub * bins.n1, self.sub * bins.n2, bins.extent)
        lam = np.atleast_2d(self.link(self.field.sample(rng, fine)))                 # (1 or T, p_fine)
        Lam_fine = total * lam / lam.sum()                                            # expected count per fine cell
        s = self.sub
        Lam = Lam_fine.reshape(-1, bins.n1, s, bins.n2, s).sum((2, 4)).reshape(-1, bins.K)
        Lam = Lam[0] if Lam.shape[0] == 1 else Lam
        return self.counts.sample(rng, Lam), Lam


# ---------------------------------------------------------------- presets
def inverse_cox_model(alpha, kappa, counts=None):
    """Inverse-intensity Cox model: Gaussian field on v = bar_lambda / lambda (mean 1), inverse link."""
    return CountModel(SpatialField(alpha, kappa, mean=1.0), "inv", counts)

def lgcp_model(alpha, kappa, counts=None):
    """LGCP: Gaussian field on log lambda (mean 0), log link."""
    return CountModel(SpatialField(alpha, kappa, mean=0.0), "log", counts)
