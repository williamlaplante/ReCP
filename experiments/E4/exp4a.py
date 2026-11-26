"""Experiment 4a (formerly experiments/E1/exp1e.py): covariates on simulated data.
DFD-CP (covariates in the latent Gaussian, on the scale of z) and R-INLA (covariates log-linear, as fixed effects) on simulated data with two covariates of known effect.

Each method has its own model, so its coefficients have their own meaning; the experiment separates two questions.
  1. Calibration: is each method's interval for its OWN coefficients right, on data from its own model?
       DFD-CP on "inverse" data: beta on the scale of z (true b_z), with the true offset c (the meaning of beta depends on c).
       R-INLA on "lgcp" data: beta on the log scale (true b_log).
     Scores: coverage of the 95% interval, bias, and the sd of the estimates across data sets against the mean
     posterior sd (equal if the intervals have the right width).
  2. Agreement across models: the average partial effect of each covariate on the log intensity,
       APE_j = (1/K) sum_k d log Lambda_k / d x_kj   (per sd of covariate j),
     a quantity every model defines (= beta_j under the log link).  DFD-CP: d log r / d z = -(r + c)^2 / r, so
     APE_j = beta_j * mean_k(-(r_k + c)^2 / r_k), with r_k the posterior median relative rate (the average over 4,096 bins
     is treated as fixed; the interval is that of beta_j, rescaled).  R-INLA: beta_j.  True APE from the true intensity.
     Scores: bias and RMSE across data sets, for both methods on both true models (no coverage claim across models).
Maps are scored as in exp1a (RMSE of the log rate, NLPD of fresh counts, coverage of the true rate).

Covariates (per data set; constant within a bin, standardised over the bins as both methods do):
    x1  a smooth Gaussian field (range 0.5), averaged within bins;   x2  the east-west coordinate of the bin centre.
True models (field Z of range 0.3, drawn on 3 x 3 cells per bin; effects matched at average intensity, where
d log r / d z = -(1 + c)^2 = -2.25):
    "inverse"  r = 1/z - c,  z = z0 + x^T b_z + Z,  c = 0.5,  b_z = (-0.06, 0.04),  sd(Z) = 0.08;  z0 solved per data set
               so that the mean relative intensity is exactly 1 (the truth is then exactly in DFD-CP's model family);
               fields with z outside (0.02, 1/c] are redrawn (rare).
    "lgcp"     log r = b0 + x^T b_log + Z,  b_log = -(1 + c)^2 b_z = (0.135, -0.09),  sd(Z) = 0.18,  b0 such that mean r = 1.
DFD-CP uses c = 0.5 (the truth) on "inverse" data, for question 1, and its default offset rule on "lgcp" data.

Outputs, in experiments/E4/output/:
    exp4a_runs.csv      one row per (true model, events per bin, seed, method)
    exp4a_summary.csv   per (true model, events per bin, method): coverage, bias, sd of estimates, posterior sd, APE
                        bias and RMSE, map scores, time
Run from the repo root:
    python experiments/E4/exp4a.py                 64 x 64 bins, 3.5 and 35 events per bin, 50 seeds (~15-20 min)
    python experiments/E4/exp4a.py --only DFD-CP   one method (the other's rows are kept)
    python experiments/E4/exp4a.py --quick         32 x 32 bins, 3.5 events per bin, 3 seeds, to output/quick/
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(HERE)
sys.path.append(os.path.join(HERE, "../E1"))

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from basis import hat_basis, indicator_basis, kappa_from_range, alpha_from_sigma, sample_prior
from data import Bins, exposure
from inference import DFDCP, RINLA
import exp1a

# ---------------------------------------------------------------- settings
C_TRUE = 0.5
B_Z = np.array([-0.06, 0.04])                       # inverse-link truth: coefficients on the scale of z, per sd
B_LOG = -(1 + C_TRUE) ** 2 * B_Z                    # LGCP truth: log effects, matched at average intensity
SD_FIELD = {"inverse": 0.08, "lgcp": (1 + C_TRUE) ** 2 * 0.08}
RANGE, RANGE_X1, SUB = 0.3, 0.5, 3
OWN = {"DFD-CP": "inverse", "R-INLA (eb)": "lgcp"}  # each method's own model
methods = list(OWN)
budget = 600.0
N_COV = len(B_Z)
OUT = os.path.join(HERE, "output")


def covariates(rng, n):
    """x1 (smooth field averaged within bins) and x2 (east-west coordinate), standardised over the bins: (n * n, 2)."""
    fine = indicator_basis(SUB * n, SUB * n)
    k = kappa_from_range(RANGE_X1)
    x1 = sample_prior(rng, fine, 0.0, alpha_from_sigma(k, 1.0), k).reshape(n, SUB, n, SUB).mean(axis=(1, 3)).ravel()
    x2 = np.repeat((np.arange(n) + 0.5) / n, n)                                  # bin k = i * n + j, i along x
    X = np.c_[x1, x2]
    return (X - X.mean(axis=0)) / X.std(axis=0)


def simulate(truth, bins, seed, events_per_bin):
    """Counts y, expected counts Lambda, fresh counts y_new, covariates X, true APE (per sd, on log Lambda)."""
    n = bins.n1
    rng = np.random.default_rng(seed)
    X = covariates(rng, n)
    Xf = np.broadcast_to(X.reshape(n, 1, n, 1, N_COV), (n, SUB, n, SUB, N_COV)).reshape(-1, N_COV)
    fine = indicator_basis(SUB * n, SUB * n)
    kappa = kappa_from_range(RANGE)
    while True:
        Z = sample_prior(rng, fine, 0.0, alpha_from_sigma(kappa, SD_FIELD[truth]), kappa)
        if truth == "lgcp":
            r = np.exp(Xf @ B_LOG + Z)
            r = r / r.mean()
            cells = lambda v: v.reshape(n, SUB, n, SUB).mean(axis=(1, 3)).ravel()
            ape = np.tile(B_LOG, (bins.K, 1)).mean(axis=0)                     # = B_LOG
            break
        lin = Xf @ B_Z + Z
        z0 = brentq(lambda a: np.mean(1 / (a + lin) - C_TRUE) - 1, -lin.min() + 1e-9, 50.0)
        z = z0 + lin
        if z.min() > 0.02 and z.max() <= 1 / C_TRUE:
            r = 1 / z - C_TRUE
            cells = lambda v: v.reshape(n, SUB, n, SUB).mean(axis=(1, 3)).ravel()
            dlog = -cells(1 / z**2) / cells(r)                                   # d log Lambda_k / d z (per unit shift)
            ape = (dlog[:, None] * B_Z[None, :]).mean(axis=0)
            break
    Lam = events_per_bin * cells(r)
    return rng.poisson(Lam).astype(float), Lam, rng.poisson(Lam).astype(float), X, ape


def fit(method, truth, bins, basis, y, seed, X):
    """Fit; return the method, its info, its own coefficients (lo, mid, hi) and its APE (lo, mid, hi)."""
    if method == "DFD-CP":
        f = DFDCP(basis, bins, seed=seed, X=X, c=C_TRUE if truth == "inverse" else "typical", offset="global").fit(y)   # covariates: global offset
        lo, mid, hi = f.coef_interval(0.95)
        r = np.asarray(f.rate_interval(0.95)[1])
        g = np.mean(f.dlogr_dlatent(r))                                           # mean d log r / d z
        ape = tuple(g * v for v in (hi, mid, lo)) if g < 0 else (g * lo, g * mid, g * hi)
        return f, dict(time_compute=f.t_fit, range=f.range, sigma=f.sigma, c=f.c_typical, version=f.version), (lo, mid, hi), ape
    f = RINLA(bins, n_nodes=basis.shape[0], int_strategy="eb", timeout=budget, X=X).fit(y)
    fx = f.fixed.loc[[f"cov{j + 1}" for j in range(N_COV)]]
    coef = (fx["0.025quant"].to_numpy(), fx["mean"].to_numpy(), fx["0.975quant"].to_numpy())
    return f, dict(time_compute=f.t_run, range=f.hyper.loc["Range for s", "mean"],
                   sigma=f.hyper.loc["Stdev for s", "mean"]), coef, coef


def summarise(runs):
    rows = []
    for (truth, epb, n, method), d in runs[runs["status"] == "ok"].groupby(["truth", "events_per_bin", "n_bins", "method"],
                                                                          sort=False):
        row = dict(truth=truth, events_per_bin=epb, n_bins=n, method=method, n_seeds=len(d),
                   time_compute=d["time_compute"].mean(), RMSE=d["RMSE"].mean(), NLPD=d["NLPD"].mean(),
                   map_coverage=d["coverage"].mean())
        for j in range(1, N_COV + 1):
            if OWN[method] == truth:                                              # question 1: own coefficients
                err = d[f"coef_mid{j}"] - d[f"coef_true{j}"]
                row.update({f"coef_cover{j}": d[f"coef_cover{j}"].mean(), f"coef_bias{j}": err.mean(),
                            f"coef_bias_se{j}": err.std() / np.sqrt(len(d)), f"coef_sd_est{j}": err.std(),
                            f"coef_sd_post{j}": ((d[f"coef_hi{j}"] - d[f"coef_lo{j}"]) / (2 * 1.959964)).mean()})
            err = d[f"ape_mid{j}"] - d[f"ape_true{j}"]                            # question 2: APE, both truths
            row.update({f"ape_true{j}": d[f"ape_true{j}"].mean(), f"ape_bias{j}": err.mean(),
                        f"ape_rmse{j}": np.sqrt((err**2).mean())})
        rows.append(row)
    return pd.DataFrame(rows)


def save(rows):
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, "exp4a_runs.csv"), index=False)
    if (runs["status"] == "ok").any():
        s = summarise(runs)
        s.to_csv(os.path.join(OUT, "exp4a_summary.csv"), index=False)
        return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=methods)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n, epbs, seeds = (32, [3.5], range(3)) if args.quick else (64, [3.5, 35.0], range(50))
    if args.quick:
        OUT = os.path.join(HERE, "output", "quick")
    os.makedirs(OUT, exist_ok=True)
    todo = exp1a.available(args.only or methods)
    rows = []
    if args.only and os.path.exists(os.path.join(OUT, "exp4a_runs.csv")):
        old = pd.read_csv(os.path.join(OUT, "exp4a_runs.csv"))
        rows = old[~old["method"].isin(todo)].to_dict("records")

    b0, B0 = Bins(16), hat_basis(17)                                             # warm-up, not recorded
    yw, _, _, Xw, _ = simulate("lgcp", b0, 0, 3.5)
    for method in todo:
        fit(method, "lgcp", b0, B0, yw, 0, Xw)

    bins, basis = Bins(n), hat_basis(n + 1)
    for truth in ["inverse", "lgcp"]:
        for epb in epbs:
            for seed in seeds:
                y, Lam, y_new, X, ape_true = simulate(truth, bins, seed, epb)
                for method in todo:
                    row = dict(truth=truth, events_per_bin=epb, n_bins=n, seed=seed, method=method)
                    try:
                        f, info, coef, ape = fit(method, truth, bins, basis, y, seed, X)
                        sc = exp1a.score(f, Lam / np.asarray(exposure(y, bins)), y_new)
                        row.update(status="ok", **info, RMSE=sc["RMSE"], NLPD=sc["NLPD"], coverage=sc["coverage"])
                        true_coef = B_Z if method == "DFD-CP" else B_LOG
                        for j in range(N_COV):
                            row.update({f"coef_lo{j + 1}": coef[0][j], f"coef_mid{j + 1}": coef[1][j],
                                        f"coef_hi{j + 1}": coef[2][j],
                                        f"ape_lo{j + 1}": ape[0][j], f"ape_mid{j + 1}": ape[1][j],
                                        f"ape_hi{j + 1}": ape[2][j], f"ape_true{j + 1}": ape_true[j]})
                            if OWN[method] == truth:
                                row.update({f"coef_true{j + 1}": true_coef[j],
                                            f"coef_cover{j + 1}": float(coef[0][j] <= true_coef[j] <= coef[2][j])})
                        msg = (f"time {row['time_compute']:6.2f}s  RMSE {row['RMSE']:.3f}  APE "
                               + "  ".join(f"{ape[1][j]:+.3f} (true {ape_true[j]:+.3f})" for j in range(N_COV)))
                    except Exception as err:                                     # record and keep going
                        row.update(status="error", error=repr(err))
                        msg = f"FAILED: {err!r}"
                    rows.append(row)
                    print(f"{truth:8s} {epb:5.1f}/bin seed {seed:2d}  {method:12s} {msg}", flush=True)
                    save(rows)

    s = save(rows)
    pd.set_option("display.width", 250)
    print(f"\nQuestion 1, own coefficients (DFD-CP: b_z = {B_Z} on inverse data; R-INLA: b_log = {B_LOG} on lgcp data):")
    c1 = ["truth", "events_per_bin", "method"] + [f"coef_{k}{j}" for j in (1, 2) for k in ("cover", "bias", "sd_est", "sd_post")]
    print(s[[c for c in c1 if c in s]].dropna(subset=["coef_cover1"]).round(4).to_string(index=False))
    print("\nQuestion 2, average partial effect on log intensity (both methods, both truths), and maps:")
    c2 = ["truth", "events_per_bin", "method"] + [f"ape_{k}{j}" for j in (1, 2) for k in ("true", "bias", "rmse")] + \
         ["RMSE", "map_coverage", "time_compute"]
    print(s[[c for c in c2 if c in s]].round(4).to_string(index=False))
