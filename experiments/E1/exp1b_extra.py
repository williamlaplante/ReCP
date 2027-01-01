"""Experiment 1b, extra methods: compute time of MCMC (inference/mcmc.py) and VI (inference/vi.py) on the scaling
datasets of exp1b (LGCP truth, 3.5 expected events per bin, seeds 0-4, 32 x 32 to 512 x 512 bins), each on the LGCP,
with a budget of 1000 seconds per fit (17 Nov 2026: the budget of Figure 3 for all methods).  After a fit over budget,
a method is not run on larger grids.
  MCMC  hyperparameters fixed at those of R-INLA (eb) for the same dataset (exp1b_runs.csv, exp1b_nolimit_runs.csv at
        512 x 512), as in exp1f: its time does not include estimating them.
  VI    Gaussian VI on the same mesh, hyperparameters by the ELBO and PC priors (as in exp1g).
Scored with exp1a.score.

Output: experiments/E1/output/exp1b_extra_runs.csv (rewritten after every fit).
Run:    python experiments/E1/exp1b_extra.py                 (both methods, about 3 h)
        python experiments/E1/exp1b_extra.py --method MCMC   (one method)
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(HERE)

import numpy as np
import pandas as pd

import exp1a
from basis import hat_basis
from data import Bins, exposure
from inference.mcmc import LGCPMCMC

grid_sizes = [32, 64, 128, 192, 256, 384, 512]
seeds = range(5)
BUDGET = 1000.0


def fit(method, n, bins, basis, y, seed, hp):
    if method == "MCMC":
        h = hp[(hp.n_bins == n) & (hp.seed == seed)]
        f = LGCPMCMC(basis, bins, float(h["range"].iloc[0]), float(h["sigma"].iloc[0]), seed=seed, timeout=BUDGET).fit(y)
        return f, dict(rhat_max=f.rhat_max, ess_min=f.ess_min)
    from inference.vi import VI
    f = VI(basis, bins, timeout=BUDGET).fit(y)
    return f, dict(range=f.range, sigma=f.sigma, n_iter=f.n_iter, converged=f.converged, at_bound=f.at_bound)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", nargs="+", default=["MCMC", "VI"], choices=["MCMC", "VI"])
    args = ap.parse_args()
    hp = pd.concat([pd.read_csv(os.path.join(exp1a.OUT, f)) for f in ["exp1b_runs.csv", "exp1b_nolimit_runs.csv"]])
    hp = hp[(hp.truth == "lgcp") & (hp.method == "R-INLA (eb)") & (hp.status == "ok")]
    path = os.path.join(exp1a.OUT, "exp1b_extra_runs.csv")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["method"])
    rows = old[~old["method"].isin(args.method + ["SVGP"])].to_dict("records")  # other methods' results are kept (not the old VI's)
    yw = exp1a.simulate("lgcp", Bins(16), 0, 3.5)[0]                            # warm-up, not recorded
    LGCPMCMC(hat_basis(17), Bins(16), 0.3, 1.0, n_warmup=20, n_samples=20).fit(yw)
    if "VI" in args.method:
        from inference.vi import VI
        VI(hat_basis(17), Bins(16)).fit(yw)
    for method in args.method:
        for n in grid_sizes:
            bins, basis = Bins(n), hat_basis(n + 1)
            over = False
            for seed in seeds:
                y, Lam, y_new = exp1a.simulate("lgcp", bins, seed, 3.5)
                row = dict(truth="lgcp", n_bins=n, p=basis.p, seed=seed, method=method)
                try:
                    f, info = fit(method, n, bins, basis, y, seed, hp)
                    rate_true = Lam / np.asarray(exposure(y, bins))
                    row.update(status="ok", time_compute=f.t_fit, time_total=f.t_fit, **info,
                               **exp1a.score(f, rate_true, y_new))
                    msg = f"time {f.t_fit:7.1f}s  RMSE_r {row['RMSE_r']:.3f}"
                except TimeoutError:
                    row.update(status="timeout")
                    msg, over = f"over budget ({BUDGET:.0f} s)", True
                except Exception as err:                                        # record and keep going
                    row.update(status="error", error=repr(err))
                    msg = f"FAILED: {err!r}"
                rows.append(row)
                print(f"lgcp {n}x{n} seed {seed}  {method}  {msg}", flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)
                if over:
                    break
            if over:
                print(f"{method} over budget at {n}x{n}: larger grids not run", flush=True)
                break
