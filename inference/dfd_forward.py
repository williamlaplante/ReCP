"""DFD-CP (forward): Cox process with a Gaussian field on the relative intensity itself (identity link),
generalised posterior from the forward-ratio discrete Fisher divergence.  Same inference as DFD-CP (inference/dfd.py),
which it subclasses; only the link, the loss, the weights and the held-out score differ.

Model:      y_k ~ Pois(Lambda_k),  Lambda_k = e_k z_k,  z = A theta > 0,  theta ~ N(1, Q^{-1})  (flat intensity: z = 1).
Loss:       forward DFD,  E_q[(p(y+1)/p(y) - q(y+1)/q(y))^2]  (proper; zero only at p = q).  Up to a constant,
            l(Lambda) = Lambda^2 / (y+1)^2 - 2 Lambda 1{y >= 1} / y,
            quadratic in Lambda, so in z  ->  Gaussian site on z_k:
            tau_k = 2 beta_k e_k^2 / (y_k+1)^2,    nu_k = 2 beta_k e_k 1{y_k >= 1} / y_k.
            Zero counts give curvature (tau_k > 0), so no offset is needed (c = 0).
Weights:    beta_k = H / J of this loss at Lambda = e_k (data-free; posterior variance = sandwich variance),
            H = 2 E[1/(y+1)^2],  J = Var of the gradient  (beta_forward; sums over the Poisson pmf).
Posterior:  P = Q + A^T diag(tau) A,   P m = Q 1 + A^T nu   (ONE solve);  theta | y ~ N(m, P^{-1}) truncated to z > 0.
Tuning:     as DFD-CP (v3.0): binomial thinning; stage 1, the plug-in held-out Poisson score
            S = sum_k y_te_k log L_k - L_k,  L_k = (1-q) e_k z_k(y_tr);  stage 2 (default), the held-out predictive log
            score of inference/dfd.py with the identity link r = z and z truncated to (0, inf).  PC priors; L-BFGS-B with
            exact adjoint gradients.  Variances exact by selected inversion, as DFD-CP.
Outputs:    intervals from the marginal of z_k truncated to (0, inf) (closed-form quantiles), r = z.
"""
import numpy as np
from scipy.special import gammaln, xlogy

from inference.dfd import DFDCP, Z_MIN, R_MIN


def beta_forward(Lam):
    """beta = H / J for the forward DFD loss at y ~ Pois(Lam):  l'(Lam) = 2 (Lam a - b),  a = 1/(y+1)^2,  b = 1{y>=1}/y,
    so beta = E[a] / (2 Var(Lam a - b))  (E[Lam a - b] = 0: the loss is proper).  Exact sums over the pmf."""
    Lam = np.asarray(Lam, dtype=float)
    u, inv = np.unique(Lam, return_inverse=True)
    y = np.arange(int(u.max() + 12 * np.sqrt(u.max()) + 40) + 1)
    p = np.exp(xlogy(y, u[:, None]) - u[:, None] - gammaln(y + 1))
    a, b = 1.0 / (y + 1) ** 2, np.where(y > 0, 1.0 / np.maximum(y, 1), 0.0)
    g = u[:, None] * a - b
    var = (p * g**2).sum(1) - (p * g).sum(1) ** 2
    return ((p @ a) / (2 * var))[inv].reshape(Lam.shape)


class DFDCPForward(DFDCP):
    version = "forward v1"

    def __init__(self, basis, bins, q=0.8, n_splits=1, seed=0, n_samples=500,
                 prior_range=(0.05, 0.05), prior_sigma=(2.0, 0.05), m_quad=2):
        """As DFDCP, with no offset (c = 0) and prior mean 1 (flat intensity)."""
        super().__init__(basis, bins, q=q, n_splits=n_splits, seed=seed, n_samples=n_samples,
                         prior_range=prior_range, prior_sigma=prior_sigma, c=0.0, mu0=1.0, m_quad=m_quad)

    def sites(self, y, e):
        """Forward DFD sites (tau, nu) and the data-free weights beta = beta_forward(e).
        Bins with e = 0 (outside the window) carry no data: tau = nu = 0."""
        obs = e > 0
        tau, nu, beta = np.zeros_like(e), np.zeros_like(e), np.zeros_like(e)
        y, e = y[obs], e[obs]
        beta[obs] = beta_forward(e)
        tau[obs] = 2 * beta[obs] * e**2 / (y + 1) ** 2
        nu[obs] = 2 * beta[obs] * e * np.where(y > 0, 1.0 / np.maximum(y, 1), 0.0)
        return tau, nu, beta

    def score(self, psi, Y_tr, Y_te):
        """S(psi) = mean over splits of sum_k y_te_k log L_k - L_k,  L_k = (1-q) e_k z_k(y_tr);  exact gradient
        dS/dpsi_j = lam^T dQ_j (mu - m),   P lam = A^T g,   g = dS/dz = y_te / z - (1-q) e."""
        Q, dQ = self.prior(psi)
        A, e, e_te = self.At, self.q * self.e, (1 - self.q) * self.e
        S, grad = 0.0, np.zeros(len(psi))
        for y, y_te in zip(Y_tr, Y_te):
            s = self.solve(y, e, Q)
            z = A @ s.m
            zc = np.maximum(z, Z_MIN)
            L = e_te * zc
            S += (xlogy(y_te, L) - L).sum()
            g = np.where(z > Z_MIN, y_te / zc - e_te, 0.0)
            lam = s.solve(A.T @ g)
            grad += [lam @ (D @ (self.mu0 - s.m)) for D in dQ]
        return S / len(Y_tr), grad / len(Y_tr)

    def link(self, z):
        """Relative rate r = lambda / lambda_bar = z  (floored at R_MIN)."""
        return np.maximum(z, R_MIN)

    def drate(self, z):
        """d r / d z for r = link(z) (0 where the floor R_MIN is active); used by the predictive tuning score."""
        return np.where(z > R_MIN, 1.0, 0.0)

    def rate_interval(self, level=0.95):
        """(lo, median, hi) of r_k = z_k, from the marginal of z_k truncated to (0, inf)."""
        a = (1 - level) / 2
        return tuple(self._unflatten(self.link(self.z_quantile(p))) for p in (a, 0.5, 1 - a))
