"""Experiment 1a: accuracy of DFD-CP and R-INLA on simulated data, at a fixed grid and increasing intensity.

True models:  "inverse"  Gaussian field on lambda_bar / lambda (the DFD-CP v1 model),
              "lgcp"     Gaussian field on log lambda (the R-INLA model).
Grid 64 x 64 bins ((n+1)^2 basis nodes), 3.5 / 35 / 350 expected events per bin, 20 seeds.
Each fit is scored against the truth: RMSE of the log rate, NLPD of fresh counts, 95% coverage of the true rate
(overall and by true-intensity tercile), mean log interval width, time.
The helpers here are also used by exp1b.py.

Outputs, in experiments/E1/output/ (rewritten after every fit, so partial runs are kept):
    exp1a_runs.csv      one row per (true model, events per bin, seed, method)
    exp1a_summary.csv   mean and standard error over seeds
Look at them with view_run.ipynb.

Run:  python experiments/E1/exp1a.py
      python experiments/E1/exp1a.py --only DFD-CP    reruns DFD-CP only, keeping the other methods' results.
"""
import os
import sys
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))

import numpy as np
import pandas as pd

from basis import hat_basis, kappa_from_range, alpha_from_sigma
from data import Bins, exposure
from models import inverse_cox_model, lgcp_model
from inference import DFDCP, DFDCPForward, RINLA


# ---------------------------------------------------------------- settings
n_bins = 64                                     # bins per side
events_per_bin = [3.5, 35.0, 350.0]             # expected events per bin
seeds = range(20)
budget = 600.0                                  # seconds per fit

truths = {                                      # true model: (simulator, marginal sd of the field)
    "inverse": (inverse_cox_model, 0.35),
    "lgcp": (lgcp_model, 1.0),
}
range_true = 0.3

n_splits = 1                                    # DFD-CP thinning splits
methods = ["DFD-CP", "R-INLA (eb)", "R-INLA (auto)"]

OUT = os.path.join(HERE, "output")
METRICS = ["time_compute", "time_total", "RMSE", "NLPD", "coverage", "cov_low", "cov_mid", "cov_high",
           "log_width", "range", "sigma", "c"]


# ---------------------------------------------------------------- helpers (shared with exp1b.py)
def only(methods):
    """Command-line option --only <method> ...: rerun only these methods, keeping the other methods' earlier results.
    Returns the methods to run and whether earlier results are kept."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(methods), help="methods to (re)run; the others' results are kept")
    args = ap.parse_args()
    return (list(args.only), True) if args.only else (list(methods), False)


def kept(name, todo):
    """Rows of <name>_runs.csv for the methods not rerun (empty if there is no earlier file)."""
    path = os.path.join(OUT, f"{name}_runs.csv")
    if not os.path.exists(path):
        return []
    old = pd.read_csv(path)
    return old[~old["method"].isin(todo)].to_dict("records")


def available(methods):
    """Drop the R-INLA methods if R is not installed."""
    if shutil.which("Rscript") is None:
        print("Rscript not found: running DFD-CP only", flush=True)
        return [m for m in methods if not m.startswith("R-INLA")]
    return list(methods)


def simulate(truth, bins, seed, events_per_bin):
    """Counts y, expected counts Lambda, and fresh counts y_new (for NLPD)."""
    model, sigma = truths[truth]
    kappa = kappa_from_range(range_true)
    sim = model(alpha_from_sigma(kappa, sigma), kappa)
    rng = np.random.default_rng(seed)
    y, Lam = sim.simulate(rng, bins, total=events_per_bin * bins.K)
    return y, Lam, sim.counts.sample(rng, Lam)


def fit(method, bins, basis, y, seed):
    """Fit one method; return it and its timings / hyperparameters.
    time_compute: DFD-CP whole fit;  R-INLA 'Running' (computation, excluding setup).
    time_total:   DFD-CP whole fit;  R-INLA including R start-up and file I/O."""
    if method.startswith("DFD-CP"):
        cls = DFDCPForward if method == "DFD-CP (forward)" else DFDCP
        f = cls(basis, bins, n_splits=n_splits, seed=seed).fit(y)
        return f, dict(time_compute=f.t_fit, time_total=f.t_fit, range=f.range, sigma=f.sigma, c=f.c)
    f = RINLA(bins, n_nodes=basis.shape[0], int_strategy="eb" if "eb" in method else "auto", timeout=budget).fit(y)
    return f, dict(time_compute=f.t_run, time_total=f.t_total,
                   range=f.hyper.loc["Range for s", "mean"], sigma=f.hyper.loc["Stdev for s", "mean"])


def score(f, rate_true, y_new):
    """RMSE of the log rate, NLPD of fresh counts, 95% coverage of the true rate (overall and by true-intensity
    tercile), mean log interval width."""
    lo, med, hi = (np.asarray(v) for v in f.rate_interval(0.95))
    log_true = np.log(rate_true)
    inside = (rate_true >= lo) & (rate_true <= hi)
    tercile = np.digitize(log_true, np.quantile(log_true, [1 / 3, 2 / 3]))
    return dict(RMSE=np.sqrt(np.mean((np.log(med) - log_true) ** 2)),
                NLPD=-np.mean(np.asarray(f.predictive_logpmf(y_new))),
                coverage=inside.mean(),
                cov_low=inside[tercile == 0].mean(), cov_mid=inside[tercile == 1].mean(), cov_high=inside[tercile == 2].mean(),
                log_width=np.mean(np.log(hi / lo)))


def run_one(row, method, bins, basis, y, Lam, y_new, seed):
    """Fit and score one method; returns the completed row and a log message."""
    rate_true = Lam / np.asarray(exposure(y, bins))                                # lambda_k / lambda_bar
    try:
        f, info = fit(method, bins, basis, y, seed)
        row.update(status="ok", **info, **score(f, rate_true, y_new))
        msg = (f"time {info['time_compute']:7.2f}s  RMSE {row['RMSE']:.3f}  NLPD {row['NLPD']:.3f}  "
               f"coverage {row['coverage']:.3f}")
    except subprocess.TimeoutExpired:
        row.update(status="timeout")
        msg = f"over budget ({budget:.0f} s)"
    except Exception as err:                                                       # record and keep going
        row.update(status="error", error=repr(err))
        msg = f"FAILED: {err!r}"
    return row, msg


def save(rows, name, keys):
    """Write <name>_runs.csv and <name>_summary.csv (mean, s.e. and number of seeds over the successful fits)."""
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, f"{name}_runs.csv"), index=False)
    ok = runs[runs["status"] == "ok"]
    cols = [c for c in METRICS if c in ok]
    g = ok.groupby(keys + ["method"], sort=False)[cols]
    summary = g.mean().join(g.std() / np.sqrt(g.count()), rsuffix="_se").join(g.size().rename("n_seeds")).reset_index()
    summary.to_csv(os.path.join(OUT, f"{name}_summary.csv"), index=False)
    return runs, summary


def warm_up(methods):
    """First call pays disk / library loading: one small fit per method, not recorded."""
    bins, basis = Bins(16), hat_basis(17)
    y, _, _ = simulate("inverse", bins, 0, 3.5)
    for method in methods:
        fit(method, bins, basis, y, 0)


# ---------------------------------------------------------------- run
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    todo, keep = only(methods)
    methods = available(todo)
    warm_up(methods)

    bins, basis = Bins(n_bins), hat_basis(n_bins + 1)
    rows = kept("exp1a", methods) if keep else []
    for truth in truths:
        for epb in events_per_bin:
            for seed in seeds:
                y, Lam, y_new = simulate(truth, bins, seed, epb)
                for method in methods:
                    row = dict(truth=truth, events_per_bin=epb, n_bins=n_bins, seed=seed, method=method)
                    row, msg = run_one(row, method, bins, basis, y, Lam, y_new, seed)
                    rows.append(row)
                    print(f"{truth:8s} {epb:6.1f}/bin seed {seed:2d}  {method:14s}  {msg}", flush=True)
                    save(rows, "exp1a", ["truth", "events_per_bin"])

    runs, summary = save(rows, "exp1a", ["truth", "events_per_bin"])
    print(summary[["truth", "events_per_bin", "method", "time_compute", "RMSE", "NLPD", "coverage",
                   "cov_low", "cov_mid", "cov_high"]].round(3).to_string(index=False))
