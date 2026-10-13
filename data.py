"""Bins on a rectangle (optionally masked to a polygon window), quadrature, the bin-averaging matrix A, exposures,
and binning of an observed point pattern."""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from basis import UNIT


@dataclass(frozen=True)
class Bins:
    n1: int                       # bins along x
    n2: int = None                # bins along y (default n1)
    extent: tuple = UNIT          # (x0, x1, y0, y1)
    frac: np.ndarray = field(default=None, compare=False, repr=False)   # fraction of each bin inside the window (None: all)

    def __post_init__(self):
        if self.n2 is None:
            object.__setattr__(self, "n2", self.n1)

    @property
    def K(self):
        return self.n1 * self.n2

    @property
    def cell_area(self):
        """Area of a whole bin."""
        x0, x1, y0, y1 = self.extent
        return (x1 - x0) * (y1 - y0) / self.K

    @property
    def area(self):
        """|S_k| = area of bin k inside the window (0 for bins outside it)."""
        a = np.full(self.K, self.cell_area)
        return a if self.frac is None else a * self.frac

    def index(self, x):
        """Bin k containing each point x (N, 2)."""
        x0, x1, y0, y1 = self.extent
        i = np.clip(((x[:, 0] - x0) / (x1 - x0) * self.n1).astype(int), 0, self.n1 - 1)
        j = np.clip(((x[:, 1] - y0) / (y1 - y0) * self.n2).astype(int), 0, self.n2 - 1)
        return i * self.n2 + j


def quadrature(bins, m=2):
    """Midpoint rule with m x m points per bin: nodes x_i, weights w_i, bin index k(i)."""
    x0, x1, y0, y1 = bins.extent
    gx = x0 + (np.arange(bins.n1 * m) + 0.5) * (x1 - x0) / (bins.n1 * m)
    gy = y0 + (np.arange(bins.n2 * m) + 0.5) * (y1 - y0) / (bins.n2 * m)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    x = np.stack([X.ravel(), Y.ravel()], axis=1)
    w = np.full(len(x), (x1 - x0) * (y1 - y0) / len(x))
    return x, w, bins.index(x)


def build_A(basis, bins, m=2):
    """A_kj = sum_{i in I_k} (w_i / |cell|) phi_j(x_i),  so  z_k = a_k^T theta ≈ average of v over bin k.  Sparse (K, p)."""
    x, w, k = quadrature(bins, m)
    W = sp.csr_matrix((w / bins.cell_area, (k, np.arange(len(x)))), shape=(bins.K, len(x)))
    return (W @ basis.phi(x)).tocsr()


def exposure(y, bins):
    """e_k = lambda_bar |S_k|,  lambda_bar = sum y / (|S| x #time steps)  (|S_k|: area inside the window)."""
    T = 1 if y.ndim == 1 else y.shape[0]
    return y.sum() / (bins.area.sum() * T) * bins.area

# ---------------------------------------------------------------- observed point patterns
def inside(x, rings):
    """Points x (N, 2) inside a polygon window given as a list of rings (each (M, 2) vertices), by the even-odd rule
    (so holes are rings inside rings)."""
    odd = np.zeros(len(x), bool)
    for r in rings:
        a, b = np.asarray(r, float), np.roll(np.asarray(r, float), -1, axis=0)
        step = max(1, 2_000_000 // len(a))                     # points per chunk: keeps memory at ~ 50 MB
        for s in range(0, len(x), step):
            p = x[s:s + step]
            cross = (a[None, :, 1] > p[:, None, 1]) != (b[None, :, 1] > p[:, None, 1])
            with np.errstate(divide="ignore", invalid="ignore"):
                xi = a[None, :, 0] + (p[:, None, 1] - a[None, :, 1]) * (b[None, :, 0] - a[None, :, 0]) / (b[None, :, 1] - a[None, :, 1])
            odd[s:s + step] ^= (cross & (p[:, None, 0] < xi)).sum(axis=1) % 2 == 1
    return odd


def bin_pattern(points, n1, rings=None, m=4):
    """Bin an observed point pattern.  Coordinates are rescaled so the bounding box of the window (or of the points)
    becomes [0, w] x [0, h] with max(w, h) = 1;  n1 bins along x and n2 = round(n1 h / w) along y (square bins).
    rings: polygon window (list of vertex arrays) or None for the bounding rectangle;  the fraction of each bin
    inside it is estimated with m x m points per bin.
    Returns counts y (K,), the Bins (with frac), and the map (origin, scale) from original to rescaled coordinates."""
    pts = np.asarray(points, float)
    ref = np.concatenate([np.asarray(r, float) for r in rings]) if rings is not None else pts
    origin = ref.min(axis=0)
    scale = (ref.max(axis=0) - origin).max()
    w, h = (ref.max(axis=0) - origin) / scale
    n2 = max(1, int(round(n1 * h / w)))
    frac = None
    if rings is not None:
        r = [(np.asarray(v, float) - origin) / scale for v in rings]
        x, _, k = quadrature(Bins(n1, n2, (0.0, w, 0.0, h)), m)
        frac = np.bincount(k, weights=inside(x, r), minlength=n1 * n2) / m**2
    bins = Bins(n1, n2, (0.0, float(w), 0.0, float(h)), frac)
    y = np.bincount(bins.index((pts - origin) / scale), minlength=bins.K).astype(float)
    return y, bins, (origin, scale)
