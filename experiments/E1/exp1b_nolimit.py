"""Experiment 1b, complement: R-INLA (eb) on the largest grid of exp1b (512 x 512 bins, LGCP truth, 3.5 expected
events per bin, seeds 0-4: the same datasets as exp1b), without exp1b's 600-second budget (limit: 3600 s), so that
Figure 3 can show its time where exp1b recorded a timeout.  Scored like exp1b (exp1a.run_one / score).

Output: experiments/E1/output/exp1b_nolimit_runs.csv (rewritten after every fit; --resume skips the seeds done).
Run:    python experiments/E1/exp1b_nolimit.py            (about 10-15 min per fit)
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(HERE)

import pandas as pd

import exp1a
from basis import hat_basis
from data import Bins

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512, help="bins per side")
    ap.add_argument("--method", default="R-INLA (eb)", choices=["R-INLA (eb)", "R-INLA (auto)"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--budget", type=float, default=3600.0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    exp1a.budget = args.budget                                                 # read by exp1a.fit / run_one
    path = os.path.join(exp1a.OUT, "exp1b_nolimit_runs.csv")
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["n_bins"], r["method"], r["seed"]) for r in rows if r["status"] == "ok"} if args.resume else set()
    if not args.resume:
        rows = [r for r in rows if not (r["n_bins"] == args.n and r["method"] == args.method)]
    exp1a.warm_up([args.method])
    bins, basis = Bins(args.n), hat_basis(args.n + 1)
    for seed in args.seeds:
        if (args.n, args.method, seed) in done:
            continue
        y, Lam, y_new = exp1a.simulate("lgcp", bins, seed, 3.5)
        row = dict(truth="lgcp", n_bins=args.n, p=basis.p, seed=seed, method=args.method)
        row, msg = exp1a.run_one(row, args.method, bins, basis, y, Lam, y_new, seed)
        rows.append(row)
        print(f"lgcp {args.n}x{args.n} seed {seed}  {args.method}  {msg}", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
