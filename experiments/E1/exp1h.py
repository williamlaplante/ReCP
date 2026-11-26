"""Experiment 1h: exact-Bayes reference for ReCP (inference/mcmc_recp.py) on the datasets of exp1a (64 x 64 bins;
inverse-link and LGCP truths; 0.35, 3.5 and 35 expected events per bin; same seeds, hence the same data).

For each dataset: ReCP-GB (DFDCP, as in exp1a), then ReCP-MCMC, the posterior of the same ReCP model (same prior,
offsets c_k and tuned hyperparameters) with the Poisson likelihood in place of the generalised-Bayes loss, sampled by
HMC (4 chains, 300 warm-up + 500 kept).  ReCP-GB vs ReCP-MCMC isolates the cost of the loss, as R-INLA vs MCMC
(exp1f) isolates the cost of the Laplace approximation.  Both are scored with exp1a.score; R-hat, ESS, acceptance,
reflections per iteration and rejected wedge trajectories (n_stuck) are recorded.  Timing is not reported (reference).

Outputs, in experiments/E1/output/ (rewritten after every dataset; --resume skips the datasets already done):
    exp1h_runs.csv     one row per (truth, events per bin, seed, method in {ReCP-GB, ReCP-MCMC})
Run:  python experiments/E1/exp1h.py [--truth lgcp] [--epb 3.5] [--seeds 0 1] [--resume] [--out exp1h]
Sampler checked against importance sampling on 8 x 8 grids.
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
from inference import DFDCP
from inference.mcmc_recp import ReCPMCMC
import exp1a

OUT = exp1a.OUT
DIAG = ["rhat_max", "ess_min", "accept_rate", "step_size", "n_leapfrog", "n_bounce", "n_stuck"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", nargs="+", default=list(exp1a.truths))
    ap.add_argument("--epb", nargs="+", type=float, default=exp1a.events_per_bin)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(exp1a.seeds))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="exp1h")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{args.out}_runs.csv")
    rows, done = [], set()
    if args.resume and os.path.exists(path):
        rows = pd.read_csv(path).to_dict("records")
        done = {(r["truth"], r["events_per_bin"], r["seed"]) for r in rows if r["method"] == "ReCP-MCMC" and r["status"] == "ok"}
        rows = [r for r in rows if (r["truth"], r["events_per_bin"], r["seed"]) in done]

    bins, basis = Bins(exp1a.n_bins), hat_basis(exp1a.n_bins + 1)
    for truth in args.truth:
        for epb in args.epb:
            for seed in args.seeds:
                if (truth, epb, seed) in done:
                    continue
                y, Lam, y_new = exp1a.simulate(truth, bins, seed, epb)
                rate_true = Lam / np.asarray(exposure(y, bins))
                base = dict(truth=truth, events_per_bin=epb, n_bins=exp1a.n_bins, seed=seed)
                f = DFDCP(basis, bins, n_splits=exp1a.n_splits, seed=seed).fit(y)
                rows.append({**base, "method": "ReCP-GB", "status": "ok", "time_compute": f.t_fit, "range": f.range,
                             "sigma": f.sigma,
                             **exp1a.score(f, rate_true, y_new, save=exp1a.map_path(args.out, truth, epb, seed, "ReCP-GB"))})
                row = {**base, "method": "ReCP-MCMC", "range": f.range, "sigma": f.sigma}
                try:
                    m = ReCPMCMC(f, seed=seed).fit()
                    row.update(status="ok", time_compute=m.t_fit, **{k: getattr(m, k) for k in DIAG},
                               **exp1a.score(m, rate_true, y_new, save=exp1a.map_path(args.out, truth, epb, seed, "ReCP-MCMC")))
                    msg = (f"RMSE_r GB {rows[-1]['RMSE_r']:.3f} MCMC {row['RMSE_r']:.3f}  coverage GB "
                           f"{rows[-1]['coverage']:.3f} MCMC {row['coverage']:.3f}  R-hat {m.rhat_max:.3f}  "
                           f"ESS {m.ess_min:.0f}  {m.t_fit:.0f}s")
                except Exception as err:                                        # record and keep going
                    row.update(status="error", error=repr(err))
                    msg = f"FAILED: {err!r}"
                rows.append(row)
                print(f"{truth:8s} {epb:6.2f}/bin seed {seed:2d}  {msg}", flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)
