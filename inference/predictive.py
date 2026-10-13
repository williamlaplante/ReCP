"""Predictive distribution of new counts,  y_k ~ Pois(mu_k),  mu_k = s e_k r_k  with r_k from the posterior,
written as a finite mixture over rate nodes:  p(y_k) = sum_j w_j Pois(y_k; mu_kj).
Used by DFDCP and RINLA (each supplies its own nodes mu (K, n) and weights w (n,)).  s rescales the exposure,
e.g. s = (1 - q) / q to forecast the held-out part of a thinning from a fit on the kept part."""
import numpy as np
from scipy.special import gammaln, logsumexp, pdtr, xlogy


def poisson_logpmf(y, Lam):
    """log Pois(y; Lam);  Lam = 0 gives the point mass at y = 0."""
    return xlogy(y, Lam) - Lam - gammaln(y + 1)


def logpmf(y, mu, w):
    """log p(y_k), (K,)."""
    return logsumexp(poisson_logpmf(np.asarray(y, float)[:, None], mu) + np.log(w)[None, :], axis=1)


def cdf(y, mu, w):
    """P(Y_k <= y_k), (K,);  0 for y_k < 0."""
    y = np.asarray(y, float)
    F = pdtr(np.maximum(y, 0)[:, None], mu) @ w
    return np.where(y < 0, 0.0, F)


def pit(y, mu, w, rng):
    """Randomised PIT  u_k = F(y_k - 1) + V_k p(y_k),  V_k ~ U(0, 1):  uniform if the predictive is calibrated."""
    y = np.asarray(y, float)
    return cdf(y - 1, mu, w) + rng.uniform(size=len(y)) * np.exp(logpmf(y, mu, w))


def quantile(p, mu, w):
    """Smallest integer y_k with P(Y_k <= y_k) >= p, by bisection, (K,)."""
    lo = np.zeros(mu.shape[0])
    hi = np.ceil(mu.max(axis=1) + 10 * np.sqrt(mu.max(axis=1)) + 10)
    while np.any(hi > lo):
        mid = np.floor((lo + hi) / 2)
        ok = cdf(mid, mu, w) >= p
        hi, lo = np.where(ok, mid, hi), np.where(ok, lo, mid + 1)
    return lo


def interval(level, mu, w):
    """Central predictive interval (lo_k, hi_k) for the counts."""
    a = (1 - level) / 2
    return quantile(a, mu, w), quantile(1 - a, mu, w)
