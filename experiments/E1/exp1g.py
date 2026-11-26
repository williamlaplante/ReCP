"""Experiment 1g: SVGP baseline (sparse variational GP for the binned LGCP, inference/svgp.py) on the datasets of exp1a
(64 x 64 bins; inverse-link and LGCP truths; 0.35, 3.5 and 35 expected events per bin; the same seeds, hence the same
data), scored like the other methods (exp1a.score).

Needs gpytorch (pip install gpytorch).  Hyperparameters (range, sd, mean) are fitted by maximising the ELBO, with the
variational parameters; n_iter, the final ELBO and whether the stopping rule was met are recorded.

Outputs, in experiments/E1/output/ (rewritten after every fit; --resume skips the datasets already done):
    exp1g_runs.csv     one row per (truth, events per bin, seed)
    exp1g_summary.csv  mean and standard error over seeds
Run (any time; does not need exp1a's output):
    python experiments/E1/exp1g.py --seeds 0 --epb 3.5           smoke test (2 fits)
    python experiments/E1/exp1g.py                               all 2 x 3 x 20 datasets
    python experiments/E1/exp1g.py --resume                      continue an interrupted run
    python experiments/E1/exp1g.py --n-ind 24                    a coarser grid of inducing points (default 32 x 32)
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(HERE)

import numpy as np
import pandas as pd

from data import Bins, exposure
from inference.svgp import SVGP
import exp1a

OUT = exp1a.OUT
METHOD = "SVGP"
DIAG = ["n_iter", "elbo", "converged"]


def summarise(rows, name):
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, f"{name}_runs.csv"), index=False)
    ok = runs[runs["status"] == "ok"]
    cols = [c for c in exp1a.METRICS + DIAG if c in ok]
    g = ok.groupby(["truth", "events_per_bin", "method"], sort=False)[cols]
    summary = g.mean().join(g.std() / np.sqrt(g.count()), rsuffix="_se").join(g.size().rename("n_seeds")).reset_index()
    summary.to_csv(os.path.join(OUT, f"{name}_summary.csv"), index=False)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", nargs="+", default=list(exp1a.truths))
    ap.add_argument("--epb", nargs="+", type=float, default=exp1a.events_per_bin)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(exp1a.seeds))
    ap.add_argument("--n-ind", type=int, default=32, help="inducing points per side")
    ap.add_argument("--budget", type=float, default=exp1a.budget, help="seconds per fit")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    name = "exp1g" if args.n_ind == 32 else f"exp1g_ind{args.n_ind}"

    rows, done = [], set()
    path = os.path.join(OUT, f"{name}_runs.csv")
    if args.resume and os.path.exists(path):
        rows = pd.read_csv(path).to_dict("records")
        done = {(r["truth"], r["events_per_bin"], r["seed"]) for r in rows if r["status"] == "ok"}

    bins = Bins(exp1a.n_bins)
    SVGP(Bins(16), n_ind=8, max_iter=20).fit(exp1a.simulate("inverse", Bins(16), 0, 3.5)[0])   # warm-up, not recorded
    for truth in args.truth:
        for epb in args.epb:
            for seed in args.seeds:
                if (truth, epb, seed) in done:
                    continue
                y, Lam, y_new = exp1a.simulate(truth, bins, seed, epb)
                row = dict(truth=truth, events_per_bin=epb, n_bins=exp1a.n_bins, seed=seed, method=METHOD,
                           n_ind=args.n_ind)
                try:
                    f = SVGP(bins, n_ind=args.n_ind, seed=seed, timeout=args.budget).fit(y)
                    rate_true = Lam / np.asarray(exposure(y, bins))
                    row.update(status="ok", time_compute=f.t_fit, time_total=f.t_fit, range=f.range, sigma=f.sigma,
                               n_iter=f.n_iter, elbo=f.elbo, converged=f.converged,
                               **exp1a.score(f, rate_true, y_new, save=exp1a.map_path("exp1g", truth, epb, seed, METHOD)))
                    msg = (f"time {f.t_fit:7.1f}s  RMSE_r {row['RMSE_r']:.3f}  RMSE {row['RMSE']:.3f}  "
                           f"NLPD {row['NLPD']:.3f}  coverage {row['coverage']:.3f}  iters {f.n_iter}"
                           f"{'' if f.converged else ' (not converged)'}")
                except TimeoutError:
                    row.update(status="timeout")
                    msg = f"over budget ({args.budget:.0f} s)"
                except Exception as err:                                        # record and keep going
                    row.update(status="error", error=repr(err))
                    msg = f"FAILED: {err!r}"
                rows.append(row)
                print(f"{truth:8s} {epb:6.2f}/bin seed {seed:2d}  {METHOD}  {msg}", flush=True)
                summarise(rows, name)

    summary = summarise(rows, name)
    print(summary[["truth", "events_per_bin", "time_compute", "RMSE_r", "RMSE", "NLPD", "coverage", "n_iter"]]
          .round(3).to_string(index=False))
