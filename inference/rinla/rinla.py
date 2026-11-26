"""R-INLA baseline (LGCP, SPDE Matérn, PC priors), run through Rscript.

Same bins and exposures as DFDCP; the SPDE mesh is the regular lattice of the hat basis nodes,
and each bin is projected at its centroid.  Bins outside the window (exposure 0) are passed as missing counts.
Outputs the same summaries as DFDCP: rate_interval(level), predictive_logpmf / predictive_pit / predictive_interval.
Requires R with INLA:  install.packages("INLA", repos=c(getOption("repos"), INLA="https://inla.r-inla-download.org/R/stable"), dep=TRUE)
"""
import os
import signal
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from data import exposure
from inference import predictive

SCRIPT = os.path.join(os.path.dirname(__file__), "rinla_fit.R")


poisson_logpmf = predictive.poisson_logpmf


class RINLA:
    link_name = "log"

    def __init__(self, bins, n_nodes, int_strategy="auto", num_threads="1:1", rscript="Rscript", timeout=None, X=None):
        """n_nodes: mesh nodes per side, an int (square grid) or (n1, n2), e.g. basis.shape.
        int_strategy: "auto" (INLA default: integrate over hyperparameters) or "eb" (plug-in hyperparameters).
        num_threads: INLA threads, e.g. "1:1" for a single-core comparison.
        timeout: seconds; the R process and its inla child are killed after this (raises subprocess.TimeoutExpired).
        X: covariates, (K, n_cov) array, one row per bin (None: none, the model fitted before 1 Nov 2026).  They are
        standardised over the bins inside the window, as in DFD-CP, and enter the linear predictor log-linearly:
        coefficient j is the effect on the log intensity of one standard deviation of covariate j."""
        self.bins = bins
        self.n_nodes = (n_nodes, n_nodes) if np.isscalar(n_nodes) else tuple(n_nodes)
        self.int_strategy, self.num_threads, self.rscript, self.timeout = int_strategy, num_threads, rscript, timeout
        self.n_cov = 0 if X is None else np.asarray(X).reshape(bins.K, -1).shape[1]
        if self.n_cov:
            X = np.asarray(X, dtype=float).reshape(bins.K, -1)
            inside = np.asarray(bins.area) > 0
            self.x_mean, self.x_sd = X[inside].mean(axis=0), X[inside].std(axis=0)
            self.Xs = np.where(inside[:, None], (X - self.x_mean) / self.x_sd, 0.0)

    def fit(self, y):
        self.y = np.asarray(y)
        self.e = exposure(self.y, self.bins)
        x0, x1, y0, y1 = self.bins.extent
        n1, n2 = self.bins.n1, self.bins.n2
        cx = x0 + (np.arange(n1) + 0.5) * (x1 - x0) / n1
        cy = y0 + (np.arange(n2) + 0.5) * (y1 - y0) / n2
        X, Y = np.meshgrid(cx, cy, indexing="ij")                           # bin k = i * n2 + j

        with tempfile.TemporaryDirectory() as d:
            obs = np.asarray(self.e) > 0                                    # bins outside the window: missing counts
            cols = dict(x=X.ravel(), y=Y.ravel(), count=np.where(obs, np.asarray(self.y, float), np.nan),
                        E=np.where(obs, np.asarray(self.e), 1.0))
            cols.update({f"cov{j + 1}": self.Xs[:, j] for j in range(self.n_cov)})            # none without covariates
            pd.DataFrame(cols).to_csv(os.path.join(d, "data.csv"), index=False)
            pd.DataFrame(dict(x0=[x0], x1=[x1], y0=[y0], y1=[y1], n1=[self.n_nodes[0]], n2=[self.n_nodes[1]])).to_csv(
                os.path.join(d, "mesh.csv"), index=False)
            t0 = time.time()
            self._run([self.rscript, SCRIPT, d, self.int_strategy, self.num_threads])
            self.t_total = time.time() - t0                                 # includes R start-up and I/O
            out = pd.read_csv(os.path.join(d, "out.csv"))
            self.t_fit = float(open(os.path.join(d, "time.txt")).read())   # inla() call only
            self.hyper = pd.read_csv(os.path.join(d, "hyper.csv"), index_col=0)
            self.t_cpu = pd.read_csv(os.path.join(d, "cpu.csv")).iloc[0].to_dict()   # Pre, Running, Post, Total
            self.t_run = float(self.t_cpu["Running"])                          # computation only
            if self.n_cov:                                                     # fixed effects: b0, cov1, cov2, ...
                self.fixed = pd.read_csv(os.path.join(d, "fixed.csv"), index_col=0)

        self.eta_mean, self.eta_sd = np.asarray(out["mean"]), np.asarray(out["sd"])
        self.q = {0.025: np.asarray(out["q025"]), 0.5: np.asarray(out["q50"]), 0.975: np.asarray(out["q975"])}
        return self

    def rate_ratio_interval(self, level=0.95):
        """(lo, median, hi) of exp(beta_j): the factor by which one standard deviation of covariate j multiplies the
        intensity (everywhere, under the log link).  INLA's own quantiles at 95%."""
        assert level == 0.95, "INLA's quantiles are stored at 95% only"
        f = self.fixed.loc[[f"cov{j + 1}" for j in range(self.n_cov)]]
        return np.exp(f["0.025quant"].to_numpy()), np.exp(f["0.5quant"].to_numpy()), np.exp(f["0.975quant"].to_numpy())

    def _run(self, cmd):
        """Run cmd in its own process group, so a timeout also kills the inla binary R starts."""
        proc = subprocess.Popen(cmd, start_new_session=True)
        try:
            proc.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)

    def marginals(self):
        """eta_k = log(lambda_k / lambda_bar): posterior mean and variance."""
        return self.eta_mean, self.eta_sd**2

    def rate_interval(self, level=0.95):
        """(lo, median, hi) of lambda_k / lambda_bar. Uses INLA's own quantiles at 95%, Gaussian otherwise."""
        if level == 0.95:
            return np.exp(self.q[0.025]), np.exp(self.q[0.5]), np.exp(self.q[0.975])
        z = norm.ppf(0.5 + level / 2) * self.eta_sd
        return np.exp(self.eta_mean - z), np.exp(self.eta_mean), np.exp(self.eta_mean + z)

    # ---------------------------------------------------------------- predictive of new counts (see inference/predictive.py)
    def rate_nodes(self, n_gh=40):
        """Relative-rate nodes exp(eta) at Gauss-Hermite points of N(mean_k, sd_k^2), with their weights."""
        x, w = np.polynomial.hermite_e.hermegauss(n_gh)
        return np.exp(self.eta_mean[:, None] + self.eta_sd[:, None] * x[None, :]), w / w.sum()

    def predictive_logpmf(self, y_new, scale=1.0):
        """log p(y_new_k),  y_new_k ~ Pois(scale e_k r_k)  (scale = (1-q)/q: held-out part of a thinning)."""
        R, w = self.rate_nodes()
        return predictive.logpmf(np.ravel(y_new), scale * np.asarray(self.e)[:, None] * R, w)

    def predictive_pit(self, y_new, scale=1.0, seed=0):
        """Randomised PIT values of y_new (uniform if calibrated)."""
        R, w = self.rate_nodes()
        return predictive.pit(np.ravel(y_new), scale * np.asarray(self.e)[:, None] * R, w, np.random.default_rng(seed))

    def predictive_interval(self, level=0.95, scale=1.0):
        """Central predictive interval (lo, hi) for new counts."""
        R, w = self.rate_nodes()
        return predictive.interval(level, scale * np.asarray(self.e)[:, None] * R, w)