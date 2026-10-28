"""Experiment 1c: is the gap between the two conjugate links due to the method or to hyperparameter tuning?

Data:     as exp1a.py (64 x 64 bins, two true models, 3.5 / 35 / 350 expected events per bin), seeds 0-4.
Methods:  DFD-CP (inverse link, backward DFD) and DFD-CP (forward) (identity link, forward DFD), each fitted twice:
            tuned   range and sigma from the usual held-out thinning score with PC priors (as in exp1a);
            best    range and sigma minimising the RMSE against the true intensity over a (range, sigma) grid.
                    This uses the truth, so no real method can do it: it is the best each method could do.
          Reference: R-INLA (eb), tuned; the well-specified model for the "lgcp" truth (misspecified for "inverse").
Scores:   as exp1a.py (RMSE of the log rate, NLPD, 95% coverage of the true rate overall and by tercile, log width).
          The grid search uses posteriors with fewer perturb-and-solve draws; the selected (range, sigma) is then
          refitted with the default number of draws, and that fit is scored.
          best_on_edge flags a grid optimum on the edge of the grid.  Long ranges are included because the RMSE is
          nearly flat along the Matérn ridge (longer range with larger sigma): on lgcp, 35 events/bin, seed 1, the best
          RMSE varies by < 0.003 for range 0.3 ... 6, for both methods.  An optimum at range 3 is then not a concern.

Outputs, in experiments/E1/output/ (rewritten after every dataset, so partial runs are kept):
    exp1c_runs.csv      one row per (true model, events per bin, seed, method, hyperparameters)
    exp1c_summary.csv   mean and standard error over seeds
The printed tables: RMSE and coverage, mean (s.e.) over seeds, one column per (method, hyperparameters).

Run:  python experiments/E1/exp1c.py
      python experiments/E1/exp1c.py --only DFD-CP "DFD-CP (forward)"    reruns those only, keeping R-INLA's results.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)

import numpy as np
import pandas as pd

import exp1a
from exp1a import Bins, hat_basis, truths, OUT, available, simulate, run_one, score, save, warm_up, only, kept
from data import exposure
from inference import DFDCP, DFDCPForward


# ---------------------------------------------------------------- settings
events_per_bin = exp1a.events_per_bin
seeds = range(5)
range_grid = [0.075, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.9, 1.35, 2.0, 3.0]   # true range 0.3; window side 1
sigma_grid = np.geomspace(0.05, 40.0, 15)
n_samples_grid = 100                                             # perturb-and-solve draws during the grid search

dfd_methods = {"DFD-CP": DFDCP, "DFD-CP (forward)": DFDCPForward}
columns = [("R-INLA (eb)", "tuned"), ("DFD-CP", "tuned"), ("DFD-CP", "best"),
           ("DFD-CP (forward)", "tuned"), ("DFD-CP (forward)", "best")]


# ---------------------------------------------------------------- best hyperparameters
def rmse(f, rate_true):
    med = np.asarray(f.rate_interval(0.95)[1])
    return np.sqrt(np.mean((np.log(med) - np.log(rate_true)) ** 2))


def best_fit(cls, bins, basis, y, rate_true, seed):
    """Grid search of (range, sigma) by RMSE against the truth; returns the refitted posterior and its grid info."""
    f = cls(basis, bins, seed=seed, n_samples=n_samples_grid)
    grid = [(r, s, rmse(f.fit(y, psi=[np.log(r), np.log(s)]), rate_true)) for r in range_grid for s in sigma_grid]
    r, s, _ = min(grid, key=lambda g: g[2])
    edge = r in (range_grid[0], range_grid[-1]) or s in (sigma_grid[0], sigma_grid[-1])
    f = cls(basis, bins, seed=seed).fit(y, psi=[np.log(r), np.log(s)])
    return f, dict(range=r, sigma=s, c=f.c, best_on_edge=edge)


# ---------------------------------------------------------------- run
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    todo, keep = only(["R-INLA (eb)"] + list(dfd_methods))
    references = available([m for m in todo if m.startswith("R-INLA")])
    dfd_methods = {m: cls for m, cls in dfd_methods.items() if m in todo}
    warm_up(list(dfd_methods) + references)

    bins, basis = Bins(exp1a.n_bins), hat_basis(exp1a.n_bins + 1)
    keys = ["truth", "events_per_bin", "hyper"]
    rows = kept("exp1c", references + list(dfd_methods)) if keep else []
    for truth in truths:
        for epb in events_per_bin:
            for seed in seeds:
                y, Lam, y_new = simulate(truth, bins, seed, epb)
                rate_true = Lam / np.asarray(exposure(y, bins))
                base = dict(truth=truth, events_per_bin=epb, n_bins=exp1a.n_bins, seed=seed)

                # Tuned fits (as in exp1a), including the reference
                for method in references + list(dfd_methods):
                    row, msg = run_one({**base, "method": method, "hyper": "tuned"}, method, bins, basis, y, Lam, y_new, seed)
                    rows.append(row)
                    print(f"{truth:8s} {epb:6.1f}/bin seed {seed}  {method:17s} tuned  {msg}", flush=True)

                # Best-possible fits
                for method, cls in dfd_methods.items():
                    f, info = best_fit(cls, bins, basis, y, rate_true, seed)
                    row = {**base, "method": method, "hyper": "best", "status": "ok", **info, **score(f, rate_true, y_new)}
                    rows.append(row)
                    print(f"{truth:8s} {epb:6.1f}/bin seed {seed}  {method:17s} best   range {info['range']:.3f}  "
                          f"sigma {info['sigma']:.3f}  RMSE {row['RMSE']:.3f}  coverage {row['coverage']:.3f}"
                          + ("  (grid edge)" if info["best_on_edge"] else ""), flush=True)
                save(rows, "exp1c", keys)

    runs, summary = save(rows, "exp1c", keys)
    edge = runs.get("best_on_edge", pd.Series(dtype=object)).fillna(False).astype(bool)
    if edge.any():
        print(f"\nNote: {edge.sum()} of {(runs['hyper'] == 'best').sum()} best-possible fits are on the edge of the "
              f"(range, sigma) grid (see the docstring: the RMSE is nearly flat along the range-sigma ridge)", flush=True)

    # Tables: mean (s.e.) over seeds, one column per (method, hyperparameters)
    s = summary.set_index(["truth", "events_per_bin", "method", "hyper"])
    for metric in ["RMSE", "coverage"]:
        table = pd.DataFrame({f"{m}, {h}": [f"{s.loc[(t, e, m, h), metric]:.3f} ({s.loc[(t, e, m, h), metric + '_se']:.3f})"
                                             if (t, e, m, h) in s.index else "—"
                                             for t in truths for e in events_per_bin]
                              for m, h in columns},
                             index=pd.MultiIndex.from_tuples([(t, e) for t in truths for e in events_per_bin],
                                                             names=["truth", "events/bin"]))
        print(f"\n{metric}, mean (s.e.) over {len(seeds)} seeds.  R-INLA is the well-specified model for the lgcp truth only.")
        print(table.to_string())
