"""Basis functions and their matching prior:  v(x) = phi(x)^T theta,  theta ~ N(mean, (alpha Q0(kappa))^{-1}).

SPDE (alpha = 2):  Q0(kappa) = (kappa^2 C + G) C^{-1} (kappa^2 C + G) = kappa^4 C + 2 kappa^2 G + G C^{-1} G,
C = lumped (diagonal) mass matrix, G = stiffness matrix, both sparse.
Domain: rectangle extent = (x0, x1, y0, y1)."""
from typing import Callable, NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.fft import idctn
from scipy.linalg import solve_triangular

UNIT = (0.0, 1.0, 0.0, 1.0)


class Basis(NamedTuple):
    phi: Callable             # x (N, 2) -> sparse Phi (N, p),  Phi[i, j] = phi_j(x_i)
    p: int                    # number of basis functions
    shape: tuple              # (n1, n2) layout of the coefficients
    C: sp.spmatrix            # (p, p) lumped mass, diagonal
    G: sp.spmatrix            # (p, p) stiffness
    sample: Callable = None   # optional exact prior sampler (rng, mean, alpha, kappa) -> theta

    def Q0(self, kappa):
        """Sparse Q0(kappa) = kappa^4 C + 2 kappa^2 G + G C^{-1} G."""
        return kappa**4 * self.C + 2 * kappa**2 * self.G + self.G @ sp.diags(1 / self.C.diagonal()) @ self.G


def _laplacian_1d(n, h):
    """Neumann 1-D stiffness: tridiag(-1, 2, -1) / h with 1 / h at both ends."""
    d = np.full(n, 2.0)
    d[[0, -1]] = 1.0
    return sp.diags([-np.ones(n - 1), d, -np.ones(n - 1)], [-1, 0, 1]) / h


# ---------------------------------------------------------------- piecewise-constant (cell indicators)
def indicator_basis(n1, n2=None, extent=UNIT):
    """phi_j = 1{x in cell j} on an n1 x n2 grid of cells over the rectangle."""
    n2 = n1 if n2 is None else n2
    x0, x1, y0, y1 = extent
    hx, hy = (x1 - x0) / n1, (y1 - y0) / n2
    area = hx * hy

    def phi(x):
        i = np.clip(((x[:, 0] - x0) / hx).astype(int), 0, n1 - 1)
        j = np.clip(((x[:, 1] - y0) / hy).astype(int), 0, n2 - 1)
        return sp.csr_matrix((np.ones(len(x)), (np.arange(len(x)), i * n2 + j)), shape=(len(x), n1 * n2))

    C = area * sp.identity(n1 * n2)
    G = sp.kron(_laplacian_1d(n1, hx) * hy, sp.identity(n2)) + sp.kron(sp.identity(n1), _laplacian_1d(n2, hy) * hx)

    # C = area I and G share the DCT-II eigenvectors U:  G = U diag(g) U^T,  so  Q0 = U diag(q) U^T  with
    # q = kappa^4 area + 2 kappa^2 g + g^2 / area,  and  theta = mean + U (alpha q)^{-1/2} eps  is an exact draw.
    mu1 = 2 - 2 * np.cos(np.pi * np.arange(n1) / n1)           # eigenvalues of the Neumann Laplacian
    mu2 = 2 - 2 * np.cos(np.pi * np.arange(n2) / n2)
    g = area * (mu1[:, None] / hx**2 + mu2[None, :] / hy**2)   # eigenvalues of G, (n1, n2)

    def sample(rng, mean, alpha, kappa):
        q = kappa**4 * area + 2 * kappa**2 * g + g**2 / area
        eps = rng.standard_normal((n1, n2))
        return mean + idctn(eps / np.sqrt(alpha * q), norm="ortho").ravel()

    return Basis(phi, n1 * n2, (n1, n2), C.tocsr(), G.tocsr(), sample)


# ---------------------------------------------------------------- piecewise-bilinear hats (as in INLA-SPDE)
def hat_basis(n1, n2=None, extent=UNIT):
    """Bilinear hats on an n1 x n2 node grid over the rectangle.  Coefficient index j = i * n2 + l (node (i, l))."""
    n2 = n1 if n2 is None else n2
    x0, x1, y0, y1 = extent
    hx, hy = (x1 - x0) / (n1 - 1), (y1 - y0) / (n2 - 1)

    def phi(x):
        """Each point touches the 4 hats at the corners of its cell."""
        tx, ty = (x[:, 0] - x0) / hx, (x[:, 1] - y0) / hy
        i = np.clip(np.floor(tx).astype(int), 0, n1 - 2)
        l = np.clip(np.floor(ty).astype(int), 0, n2 - 2)
        fx, fy = tx - i, ty - l
        cols = np.stack([i * n2 + l, i * n2 + l + 1, (i + 1) * n2 + l, (i + 1) * n2 + l + 1], axis=1)
        vals = np.stack([(1 - fx) * (1 - fy), (1 - fx) * fy, fx * (1 - fy), fx * fy], axis=1)
        rows = np.repeat(np.arange(len(x)), 4)
        return sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(len(x), n1 * n2))

    # 1-D linear elements, Neumann boundary: lumped mass (h, half at the ends) and stiffness
    cx, cy = np.full(n1, hx), np.full(n2, hy)
    cx[[0, -1]], cy[[0, -1]] = hx / 2, hy / 2
    Cx, Cy = sp.diags(cx), sp.diags(cy)
    C = sp.kron(Cx, Cy)
    G = sp.kron(_laplacian_1d(n1, hx), Cy) + sp.kron(Cx, _laplacian_1d(n2, hy))
    return Basis(phi, n1 * n2, (n1, n2), C.tocsr(), G.tocsr())


# ---------------------------------------------------------------- prior
def alpha_from_sigma(kappa, sigma):
    """Prior scale giving marginal sd sigma:  Var v(x) ≈ 1 / (4 pi kappa^2 alpha)."""
    return 1.0 / (4 * np.pi * kappa**2 * sigma**2)


def kappa_from_range(rho):
    """Practical range rho = sqrt(8) / kappa."""
    return np.sqrt(8.0) / rho


def sample_prior(rng, basis, mean, alpha, kappa):
    """theta ~ N(mean, (alpha Q0)^{-1}):  exact DCT sampler if the basis has one, else dense Cholesky (small p only).
    rng: numpy Generator, e.g. np.random.default_rng(seed)."""
    if basis.sample is not None:
        return basis.sample(rng, mean, alpha, kappa)
    L = np.linalg.cholesky((alpha * basis.Q0(kappa)).toarray())
    return mean + solve_triangular(L.T, rng.standard_normal(basis.p), lower=False)
