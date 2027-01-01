"""Experiment 1j: sensitivity of ReCP to the thinning fraction q used to tune the hyperparameters.
Simulations: the protocol of exp1a.py (two true models, three intensities, 20 seeds, 64 x 64 bins).
Point patterns: the protocol of exp2a.py (10 outer thinning splits, held-out scores), one grid per data set.
Only ReCP's internal q changes; the final posterior uses all the counts given to the fit.
Outputs, in experiments/E1/output/:  exp1j_sim.csv, exp1j_data.csv.
Run:  python experiments/E1/exp1j.py          (after experiments/E2/get_data.R)
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")   # one thread per worker
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(os.path.join(HERE, "../E2"))

import numpy as np
import pandas as pd

import exp1a
import exp2a
from basis import hat_basis
from data import Bins, exposure
from inference import ReCP


# ---------------------------------------------------------------- settings
q_values = [0.5, 0.6, 0.7, 0.8, 0.9]                        # 0.8 is the value used in the paper
grids = {"bei": 100, "gorillas": 64, "lansing": 64}         # bins along the longer side
OUT = os.path.join(HERE, "output")


# ---------------------------------------------------------------- one fit
def sim_task(task):
    truth, epb, seed, q = task
    bins, basis = Bins(exp1a.n_bins), hat_basis(exp1a.n_bins + 1)
    y, Lam, y_new = exp1a.simulate(truth, bins, seed, epb)
    f = ReCP(basis, bins, q=q, n_splits=exp1a.n_splits, seed=seed).fit(y)
    scores = exp1a.score(f, Lam / np.asarray(exposure(y, bins)), y_new)
    return dict(truth=truth, events_per_bin=epb, seed=seed, q=q, range=f.range, sigma=f.sigma, at_bound=f.at_bound,
                **scores)


def data_task(task):
    name, split, q = task
    y, bins, basis = exp2a.load(name, grids[name])
    obs = bins.frac > 0
    y_fit = np.random.default_rng(10_000 + split).binomial(y.astype(int), exp2a.q_out).astype(float)    # as in exp2a
    f = ReCP(basis, bins, q=q, seed=split).fit(y_fit, sigma0=(0.5, 2.0))
    scores = exp2a.score(f, y - y_fit, (1 - exp2a.q_out) / exp2a.q_out, obs, split)
    return dict(dataset=name, n1=bins.n1, n2=bins.n2, split=split, q=q, range=f.range, sigma=f.sigma,
                at_bound=f.at_bound, log_score=scores["log_score"], pred_coverage=scores["pred_coverage"])


def summarise():
    """Print the mean MAE of the intensity (simulations) and the mean held-out NLPD (point patterns), by q."""
    sim = pd.read_csv(os.path.join(OUT, "exp1j_sim.csv"))
    dat = pd.read_csv(os.path.join(OUT, "exp1j_data.csv"))
    dat["NLPD"] = -dat["log_score"]
    print("\nMAE of the intensity")
    print(sim.pivot_table(index=["truth", "events_per_bin"], columns="q", values="MAE_r").round(3))
    print("\nHeld-out NLPD")
    print(dat.pivot_table(index="dataset", columns="q", values="NLPD").round(4))


# ---------------------------------------------------------------- run
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    sim = [(truth, epb, seed, q) for truth in exp1a.truths for epb in exp1a.events_per_bin for seed in exp1a.seeds
           for q in q_values]
    dat = [(name, split, q) for name in grids for split in range(exp2a.n_cv) for q in q_values]
    with ProcessPoolExecutor() as pool:
        for tasks, fit_one, out in [(sim, sim_task, "exp1j_sim.csv"), (dat, data_task, "exp1j_data.csv")]:
            rows = []
            for i, row in enumerate(pool.map(fit_one, tasks), 1):
                rows.append(row)
                if i % 25 == 0 or i == len(tasks):
                    pd.DataFrame(rows).to_csv(os.path.join(OUT, out), index=False)
                    print(f"{out}: {i}/{len(tasks)}", flush=True)
    summarise()
