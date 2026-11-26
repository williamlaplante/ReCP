"""Experiment 1b: how DFD-CP and R-INLA scale with the grid size, on simulated data from two true models.

Grid sizes n (n x n bins, (n+1)^2 basis nodes), 3.5 expected events per bin (the total grows with the grid), 5 seeds.
Every fit gets the same time budget. A method that goes over it (on any seed) is not run on larger grids
for that true model (status "skipped"): this is where it "breaks".
Truths, methods, scores and helpers: see exp1a.py.

Outputs, in experiments/E1/output/ (rewritten after every fit, so partial runs are kept):
    exp1b_runs.csv      one row per (true model, grid size, seed, method)
    exp1b_summary.csv   mean and standard error over seeds
Look at them with view_run.ipynb.

Run:  python experiments/E1/exp1b.py
      python experiments/E1/exp1b.py --only DFD-CP    reruns DFD-CP only, keeping the other methods' results.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)

import pandas as pd

from exp1a import Bins, hat_basis, truths, methods, budget, OUT, available, simulate, run_one, save, warm_up, only, kept


# ---------------------------------------------------------------- settings
grid_sizes = [32, 64, 128, 192, 256, 384, 512]  # bins per side
events_per_bin = 3.5
seeds = range(5)


# ---------------------------------------------------------------- run
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    todo, keep = only(methods)
    methods = available(todo)
    warm_up(methods)

    keys = ["truth", "n_bins", "p"]
    rows = kept("exp1b", methods) if keep else []
    for truth in truths:
        active = list(methods)
        for n in grid_sizes:
            bins, basis = Bins(n), hat_basis(n + 1)
            for seed in seeds:
                y, Lam, y_new = simulate(truth, bins, seed, events_per_bin)
                for method in methods:
                    row = dict(truth=truth, n_bins=n, p=basis.p, seed=seed, method=method)
                    if method not in active:
                        rows.append({**row, "status": "skipped"})
                        continue
                    row, msg = run_one(row, method, bins, basis, y, Lam, y_new, seed)
                    rows.append(row)
                    print(f"{truth:8s} {n:4d}x{n:<4d} p={basis.p:<7,d} seed {seed}  {method:14s}  {msg}", flush=True)
                    save(rows, "exp1b", keys)

            # Drop methods that went over budget at this grid size
            runs = pd.DataFrame(rows)
            for method in list(active):
                r = runs[(runs["truth"] == truth) & (runs["n_bins"] == n) & (runs["method"] == method)]
                if (r["status"] == "timeout").any() or (r.get("time_total", pd.Series(dtype=float)) > budget).any():
                    active.remove(method)
                    print(f"{method} over budget at {n}x{n} ({truth}): not run on larger grids", flush=True)

    runs, summary = save(rows, "exp1b", keys)
    print(summary[keys + ["method", "time_compute", "RMSE_r", "RMSE", "NLPD", "coverage"]].round(3).to_string(index=False))
