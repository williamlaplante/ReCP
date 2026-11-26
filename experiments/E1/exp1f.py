"""Experiment 1f: MCMC baseline on the datasets of exp1a (64 x 64 bins; inverse-link and LGCP truths; 3.5, 35 and 350
expected events per bin; the same seeds, hence the same data), scored like the other methods (exp1a.score).

MCMC (inference/mcmc.py) samples the posterior of the binned LGCP that R-INLA fits, by Hamiltonian Monte Carlo, with
the hyperparameters fixed, as in Taylor & Diggle (2014):
    --hyper inla  (default)  at R-INLA (eb)'s estimates for the same dataset, read from output/exp1a_runs.csv.  MCMC is
                             then the exact counterpart of R-INLA (eb): the gap between the two is the error of the
                             Laplace approximation, and the gap to DFD-CP is due to the model and loss.
    --hyper true             at the true range and sd (LGCP truth only).
Each fit runs 4 chains of 300 warm-up and 500 kept iterations; R-hat (max over bins) and ESS (min over bins) are recorded.

Outputs, in experiments/E1/output/ (rewritten after every fit; --resume skips the datasets already done):
    exp1f_runs.csv     one row per (truth, events per bin, seed): the metrics of exp1a, time, R-hat, ESS, step size
    exp1f_summary.csv  mean and standard error over seeds
Run (after exp1a.py):
    python experiments/E1/exp1f.py                              all 2 x 3 x 20 datasets
    python experiments/E1/exp1f.py --seeds 0 1 2 --epb 3.5       a subset
    python experiments/E1/exp1f.py --resume                      continue an interrupted run
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(HERE)

import numpy as np
import pandas as pd

from basis import hat_basis
from data import Bins, exposure
from inference.mcmc import LGCPMCMC
import exp1a

OUT = exp1a.OUT
METHOD = "MCMC"
DIAG = ["rhat_max", "ess_min", "accept_rate", "step_size", "n_leapfrog", "time_mode"]


def hyperparameters(truth, epb, seed, kind, inla_rows):
    """(range, sigma) for one dataset."""
    if kind == "true":
        assert truth == "lgcp", "--hyper true: the inverse-link truth has no LGCP hyperparameters"
        return exp1a.range_true, exp1a.truths["lgcp"][1]
    r = inla_rows[(inla_rows["truth"] == truth) & (inla_rows["events_per_bin"] == epb) & (inla_rows["seed"] == seed)]
    if not len(r):
        return None
    return float(r["range"].iloc[0]), float(r["sigma"].iloc[0])


def summarise(rows):
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, "exp1f_runs.csv"), index=False)
    ok = runs[runs["status"] == "ok"]
    cols = [c for c in exp1a.METRICS + DIAG if c in ok]
    g = ok.groupby(["truth", "events_per_bin", "method"], sort=False)[cols]
    summary = g.mean().join(g.std() / np.sqrt(g.count()), rsuffix="_se").join(g.size().rename("n_seeds")).reset_index()
    summary.to_csv(os.path.join(OUT, "exp1f_summary.csv"), index=False)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyper", choices=["inla", "true"], default="inla")
    ap.add_argument("--truth", nargs="+", default=list(exp1a.truths))
    ap.add_argument("--epb", nargs="+", type=float, default=exp1a.events_per_bin)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(exp1a.seeds))
    ap.add_argument("--budget", type=float, default=3600.0, help="seconds per fit")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    inla_rows = None
    if args.hyper == "inla":
        runs_1a = pd.read_csv(os.path.join(OUT, "exp1a_runs.csv"))
        inla_rows = runs_1a[(runs_1a["method"] == "R-INLA (eb)") & (runs_1a["status"] == "ok")]

    rows, done = [], set()
    path = os.path.join(OUT, "exp1f_runs.csv")
    if args.resume and os.path.exists(path):
        rows = pd.read_csv(path).to_dict("records")
        done = {(r["truth"], r["events_per_bin"], r["seed"]) for r in rows if r["status"] == "ok"}

    bins, basis = Bins(exp1a.n_bins), hat_basis(exp1a.n_bins + 1)
    for truth in args.truth:
        for epb in args.epb:
            for seed in args.seeds:
                if (truth, epb, seed) in done:
                    continue
                y, Lam, y_new = exp1a.simulate(truth, bins, seed, epb)
                row = dict(truth=truth, events_per_bin=epb, n_bins=exp1a.n_bins, seed=seed, method=METHOD,
                           hyper=args.hyper)
                hp = hyperparameters(truth, epb, seed, args.hyper, inla_rows)
                if hp is None:
                    row.update(status="no R-INLA (eb) fit in exp1a_runs.csv")
                    msg = row["status"]
                else:
                    try:
                        f = LGCPMCMC(basis, bins, *hp, seed=seed, timeout=args.budget).fit(y)
                        rate_true = Lam / np.asarray(exposure(y, bins))
                        row.update(status="ok", time_compute=f.t_fit, time_total=f.t_fit, range=hp[0], sigma=hp[1],
                                   rhat_max=f.rhat_max, ess_min=f.ess_min, accept_rate=f.accept_rate,
                                   step_size=f.step_size, n_leapfrog=f.n_leapfrog, time_mode=f.t_mode,
                                   **exp1a.score(f, rate_true, y_new,
                                                 save=exp1a.map_path("exp1f", truth, epb, seed, METHOD)))
                        msg = (f"time {f.t_fit:7.1f}s  RMSE {row['RMSE']:.3f}  NLPD {row['NLPD']:.3f}  "
                               f"coverage {row['coverage']:.3f}  R-hat {f.rhat_max:.3f}  ESS {f.ess_min:.0f}")
                    except TimeoutError:
                        row.update(status="timeout")
                        msg = f"over budget ({args.budget:.0f} s)"
                    except Exception as err:                                    # record and keep going
                        row.update(status="error", error=repr(err))
                        msg = f"FAILED: {err!r}"
                rows.append(row)
                print(f"{truth:8s} {epb:6.1f}/bin seed {seed:2d}  {METHOD}  {msg}", flush=True)
                summarise(rows)

    summary = summarise(rows)
    print(summary[["truth", "events_per_bin", "time_compute", "RMSE", "NLPD", "coverage", "rhat_max", "ess_min"]]
          .round(3).to_string(index=False))
