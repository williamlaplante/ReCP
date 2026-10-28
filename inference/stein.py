"""Stein: Cox process with a Gaussian field on the relative intensity (identity link), generalised posterior from
the Stein discrepancy of the mean-recentring Stein operator with linear test functions (note "A conjugate
generalised posterior for binned Cox processes via the mean-recentring Stein operator", Oct 2026).
Same model, prior, tuning and outputs as DFD-CP (forward) (inference/dfd_forward.py), which it subclasses;
only the loss and the weights differ, so only the Gaussian sites change.

Model:      y_k ~ Pois(Lambda_k),  Lambda_k = e_k u_k,  u = A theta (called z in the code, as in dfd_forward.py),
            theta ~ N(mu 1, Q^{-1}),  mu = 1 (flat intensity: u = 1),  truncated to u_k >= 0.
Operator:   (T_P g)(y) = g(y) - P(g),  Stein set G_lin = {g_a(y) = a y : |a| <= 1}
            ->  S(delta_y, T_{P_k(theta)}, G_lin) = |y - e_k u_k|   (note, Lemma 1).
Loss:       l_k(theta; y) = (y_k - e_k u_k)^2   (strictly proper for the Poisson mean; note, Def. 2 and Lemma 2).
Weights:    beta_k = H_k / J_k at Lambda_k = e_k,  H_k = 2 e_k^2,  J_k = 4 e_k^2 Lambda_k  ->  beta_k = 1 / (2 e_k)
            (data-free).  Then beta_k l_k = e_k u_k^2 / 2 - y_k u_k + const, a Gaussian site on u_k:
            tau_k = 2 beta_k e_k^2 = e_k,    nu_k = 2 beta_k e_k y_k = y_k.
Posterior:  P = Q + A^T diag(e) A,   P m = mu Q 1 + A^T y   (ONE solve; note, Prop. 1);
            theta | y ~ N(m, P^{-1}) truncated to u >= 0.  Empty bins still give curvature e_k: no offset needed.
            Equivalently the Bayesian posterior under the working model y_k ~ N(e_k u_k, e_k) (note, Section 4).
Tuning:     as DFD-CP (forward): binomial thinning, y_tr ~ Bin(y, q) with exposures q e (so the sites are
            tau = q e, nu = y_tr), held-out Poisson score S = sum_k y_te_k log L_k - L_k,  L_k = (1-q) e_k u_k(y_tr),
            PC priors on (range, sigma), L-BFGS with the exact adjoint gradient.
Outputs:    as DFD-CP (forward): intervals from the marginal of u_k truncated to (0, inf), relative rate r = u.
"""
import numpy as np

from inference.dfd_forward import DFDCPForward


def beta_stein(e):
    """beta = H / J of the loss (y - Lambda)^2 at y ~ Pois(Lambda), Lambda = e:  H = 2 e^2,  J = 4 e^2 Lambda  ->  1 / (2 e)."""
    return 1.0 / (2.0 * np.asarray(e, dtype=float))


class Stein(DFDCPForward):
    version = "stein v1"

    def sites(self, y, e):
        """Stein sites (tau, nu) = (e, y) and the data-free weights beta = 1 / (2 e).
        Bins with e = 0 (outside the window) carry no data: tau = nu = 0."""
        obs = e > 0
        tau, nu, beta = np.zeros_like(e), np.zeros_like(e), np.zeros_like(e)
        y, e = y[obs], e[obs]
        beta[obs] = beta_stein(e)
        tau[obs] = 2 * beta[obs] * e**2                                       # = e
        nu[obs] = 2 * beta[obs] * e * y                                       # = y
        return tau, nu, beta
