"""Test of the Stein generalised posterior (inference/stein.py) on simulated data, against DFD-CP, DFD-CP (forward)
and R-INLA.

1. Checks of the implementation (fast, on one small dataset):
   a. the mean m solves the stationarity equation of the generalised posterior (1) of the note,
          Q (m - mu 1) - sum_k beta_k grad l_k = Q (m - mu 1) - A^T (y - e ⊙ A m) = 0,
      i.e. m = argmin { (theta - mu 1)^T Q (theta - mu 1) / 2 + sum_k (y_k - e_k (A theta)_k)^2 / (2 e_k) };
   b. the sites are (tau, nu) = (e, y) and the weights beta = 1 / (2 e) (note, eq. (2) and Prop. 1);
   c. the perturb-and-solve variances match the exact diagonal of A P^{-1} A^T up to Monte Carlo error.
2. Comparison on the simulated data of Experiment 1a (experiments/E1/exp1a.py, same simulator, settings and seeds):
   64 x 64 bins, 3.5 / 35 / 350 expected events per bin, two true models ("inverse": Gaussian field on
   lambda_bar / lambda;  "lgcp": Gaussian field on log lambda), 20 seeds.  Scores against the truth, as in exp1a:
   RMSE of the log relative rate, NLPD of fresh counts, 95% coverage of the true relative rate (overall and by
   true-intensity tercile), mean log interval width, compute time.
   R-INLA: run live if Rscript is available (or with --inla live); otherwise (--inla stored) its results are read
   from experiments/E1/output/exp1a_runs.csv, which were computed on the same datasets (the datasets are
   regenerated from the seeds; the check in check_same_data() confirms they are identical to those of the E1 runs).
   Stored R-INLA times were measured on another machine, so times are comparable only when R-INLA is run live.

Outputs, in test/output/:
    stein_runs.csv      one row per (true model, events per bin, seed, method)
    stein_summary.csv   mean and standard error over seeds

Run from the LGCPs folder:  python test/test_stein.py                 (R-INLA live if Rscript is found, else stored)
                            python test/test_stein.py --inla stored   (never run R)
                            python test/test_stein.py --seeds 5       (first 5 seeds only)
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "E1"))

import subprocess

import numpy as np
import pandas as pd
import scipy.sparse as sp

import exp1a
from exp1a import simulate, score, METRICS
from basis import hat_basis
from data import Bins, exposure
from inference import DFDCP, DFDCPForward, RINLA, Stein

OUT = os.path.join(HERE, "output")
STORED = os.path.join(ROOT, "experiments", "E1", "output", "exp1a_runs.csv")
STORED_FORWARD = os.path.join(ROOT, "experiments", "E1", "output", "exp1a_forward_runs.csv")
LIVE = ["Stein", "DFD-CP", "DFD-CP (forward)"]
INLA = ["R-INLA (eb)", "R-INLA (auto)"]
CLASSES = {"Stein": Stein, "DFD-CP": DFDCP, "DFD-CP (forward)": DFDCPForward}


# ---------------------------------------------------------------- 1. checks of the implementation
def check_implementation(n=16, seed=0):
    bins, basis = Bins(n), hat_basis(n + 1)
    y, Lam, _ = simulate("lgcp", bins, seed, 3.5)
    f = Stein(basis, bins, seed=seed, n_samples=4000).fit(y)
    Q, _ = f.prior(f.psi)
    A, e, mu = f.At, f.e, f.mu0

    # a. stationarity of the generalised posterior at m
    grad = Q @ (f.m - mu) - A.T @ (y - e * (A @ f.m))
    rel = np.linalg.norm(grad) / np.linalg.norm(A.T @ y)
    print(f"  a. stationarity:  |Q (m - mu 1) - A^T (y - e A m)| / |A^T y| = {rel:.1e}  (should be at rounding level, ~1e-15)")
    assert rel < 1e-8

    # b. sites and weights
    tau, nu, beta = f.sites(y, e)
    assert np.allclose(tau, e) and np.allclose(nu, y) and np.allclose(beta, 1 / (2 * e))
    print("  b. sites (tau, nu) = (e, y) and weights beta = 1 / (2 e):  ok")

    # c. perturb-and-solve variance of u = A theta against the exact diagonal of A P^{-1} A^T
    P = (Q + A.T @ sp.diags(e) @ A).toarray()
    exact = np.einsum("ij,ji->i", A.toarray(), np.linalg.solve(P, A.toarray().T))
    ratio = f.z_var / exact
    print(f"  c. perturb-and-solve / exact variance of u_k (4000 draws):  mean {ratio.mean():.3f}, "
          f"range [{ratio.min():.3f}, {ratio.max():.3f}]  (should be ~1, Monte Carlo sd ~{np.sqrt(2 / 4000):.3f})")
    assert abs(ratio.mean() - 1) < 0.02


def check_same_data():
    """The regenerated datasets are those of the E1 runs: refit DFD-CP (forward) at the stored hyperparameters on a few
    (truth, events per bin, seed) and compare the scores with the stored ones (equal to rounding iff the data are)."""
    old = pd.read_csv(STORED_FORWARD)
    bins, basis = Bins(exp1a.n_bins), hat_basis(exp1a.n_bins + 1)
    for truth, epb, seed in [("inverse", 3.5, 0), ("lgcp", 35.0, 3), ("lgcp", 350.0, 7)]:
        y, Lam, y_new = simulate(truth, bins, seed, epb)
        r = old[(old.truth == truth) & (old.events_per_bin == epb) & (old.seed == seed)].iloc[0]
        f = DFDCPForward(basis, bins, seed=seed).fit(y, psi=[np.log(r["range"]), np.log(r["sigma"])])
        s = score(f, Lam / exposure(y, bins), y_new)
        diff = max(abs(s[k] - r[k]) for k in ["RMSE", "NLPD", "coverage", "log_width"])
        print(f"  {truth:8s} {epb:6.1f} events/bin seed {seed}:  largest score difference with the stored E1 run {diff:.1e}")
        assert diff < 1e-6


# ---------------------------------------------------------------- 2. comparison
def fit_live(method, bins, basis, y, seed):
    if method in CLASSES:
        f = CLASSES[method](basis, bins, seed=seed).fit(y)
        return f, dict(time_compute=f.t_fit, time_total=f.t_fit, range=f.range, sigma=f.sigma, c=f.c)
    return exp1a.fit(method, bins, basis, y, seed)                                  # R-INLA

def run_one(row, method, bins, basis, y, Lam, y_new, seed):
    """Fit and score one method (as exp1a.run_one); returns the completed row and a log message."""
    rate_true = Lam / np.asarray(exposure(y, bins))                                # lambda_k / lambda_bar
    try:
        f, info = fit_live(method, bins, basis, y, seed)
        row.update(status="ok", **info, **score(f, rate_true, y_new))
        msg = (f"time {info['time_compute']:7.2f}s  RMSE {row['RMSE']:.3f}  NLPD {row['NLPD']:.3f}  "
               f"coverage {row['coverage']:.3f}")
    except subprocess.TimeoutExpired:
        row.update(status="timeout")
        msg = f"over budget ({exp1a.budget:.0f} s)"
    except Exception as err:                                                       # record and keep going
        row.update(status="error", error=repr(err))
        msg = f"FAILED: {err!r}"
    return row, msg


def save(rows):
    """Write stein_runs.csv and stein_summary.csv (mean, s.e. and number of seeds over the successful fits)."""
    keys = ["truth", "events_per_bin", "method"]
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, "stein_runs.csv"), index=False)
    ok = runs[runs["status"] == "ok"]
    cols = [c for c in METRICS if c in ok]
    g = ok.groupby(keys, sort=False)[cols]
    summary = g.mean().join(g.std() / np.sqrt(g.count()), rsuffix="_se").join(g.size().rename("n_seeds")).reset_index()
    summary.to_csv(os.path.join(OUT, "stein_summary.csv"), index=False)
    return runs, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inla", choices=["live", "stored"], default=None,
                    help="run R-INLA (live) or read the E1 results on the same datasets (stored); "
                         "default: live if Rscript is found, else stored")
    ap.add_argument("--seeds", type=int, default=len(exp1a.seeds), help="number of seeds (from 0)")
    args = ap.parse_args()
    inla = args.inla or ("live" if shutil.which("Rscript") else "stored")
    seeds = range(args.seeds)
    os.makedirs(OUT, exist_ok=True)

    print("1. Checks of the implementation")
    check_implementation()
    if inla == "stored":
        check_same_data()

    print(f"\n2. Comparison on the E1a datasets (R-INLA: {inla})")
    bins, basis = Bins(exp1a.n_bins), hat_basis(exp1a.n_bins + 1)
    for m in LIVE + (INLA if inla == "live" else []):                                # warm-up, not recorded
        fit_live(m, Bins(16), hat_basis(17), simulate("inverse", Bins(16), 0, 3.5)[0], 0)
    stored = pd.read_csv(STORED) if inla == "stored" else None

    rows = []
    for truth in exp1a.truths:
        for epb in exp1a.events_per_bin:
            for seed in seeds:
                y, Lam, y_new = simulate(truth, bins, seed, epb)
                for method in LIVE + INLA:
                    row = dict(truth=truth, events_per_bin=epb, n_bins=exp1a.n_bins, seed=seed, method=method)
                    if method in INLA and inla == "stored":
                        r = stored[(stored.truth == truth) & (stored.events_per_bin == epb) & (stored.seed == seed) &
                                   (stored.method == method)]
                        row = {**r.iloc[0].to_dict(), "source": "stored (E1)"} if len(r) else {**row, "status": "missing"}
                        rows.append(row)
                        continue
                    row, msg = run_one(row, method, bins, basis, y, Lam, y_new, seed)
                    row["source"] = "live"
                    rows.append(row)
                    print(f"{truth:8s} {epb:6.1f}/bin seed {seed:2d}  {method:17s}  {msg}", flush=True)
                save(rows)

    runs, summary = save(rows)
    cols = ["truth", "events_per_bin", "method", "time_compute", "RMSE", "NLPD", "coverage",
            "cov_low", "cov_mid", "cov_high", "log_width", "n_seeds"]
    print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
