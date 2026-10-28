"""Experiment 1d: DFD-CP against the Bregman loss (paper, Appendix I), on the simulations of exp1a.py.

Grid 64 x 64 bins, both true models, 0.35 / 3.5 / 35 / 350 expected events per bin, 20 seeds.
Methods: DFD-CP and the Bregman loss, each with c from the offset rule ("rule c", typical_rate in inference/dfd.py) and with c = 2.
Same link, prior, learning-rate rule (information ratio at Lambda = e), tuning and metrics as exp1a.py.

Outputs, in experiments/E1/output/:  exp1d_runs.csv, exp1d_summary.csv  (rewritten after every fit).
Run:  python experiments/E1/exp1d.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(HERE)

import numpy as np

import exp1a as E
from inference.dfd import DFDCP
from inference.bregman import Bregman

events_per_bin = [0.35, 3.5, 35.0, 350.0]
seeds = range(20)
methods = {
    "DFD-CP (rule c)": lambda basis, bins, seed: DFDCP(basis, bins, seed=seed),
    "Bregman (rule c)": lambda basis, bins, seed: Bregman(basis, bins, seed=seed),
    "DFD-CP (c = 2)": lambda basis, bins, seed: DFDCP(basis, bins, seed=seed, c=2.0),
    "Bregman (c = 2)": lambda basis, bins, seed: Bregman(basis, bins, seed=seed, c=2.0),
}

if __name__ == "__main__":
    os.makedirs(E.OUT, exist_ok=True)
    bins, basis = E.Bins(E.n_bins), E.hat_basis(E.n_bins + 1)
    rows = []
    for truth in E.truths:
        for epb in events_per_bin:
            for seed in seeds:
                y, Lam, y_new = E.simulate(truth, bins, seed, epb)
                rate_true = Lam / np.asarray(E.exposure(y, bins))
                for name, make in methods.items():
                    row = dict(truth=truth, events_per_bin=epb, n_bins=E.n_bins, seed=seed, method=name)
                    try:
                        f = make(basis, bins, seed).fit(y)
                        row.update(status="ok", time_compute=f.t_fit, range=f.range, sigma=f.sigma, c=f.c,
                                   **E.score(f, rate_true, y_new))
                    except Exception as err:                                   # record and keep going
                        row.update(status="error", error=repr(err))
                    rows.append(row)
                    print(truth, epb, seed, name, row.get("RMSE"), flush=True)
                    E.save(rows, "exp1d", ["truth", "events_per_bin"])
