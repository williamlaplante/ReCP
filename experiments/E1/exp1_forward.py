"""Experiment 1, forward variant: the 1a and 1b runs for DFD-CP (forward) only (identity link, forward-ratio DFD;
inference/dfd_forward.py), on the same simulated data (same seeds), to compare with DFD-CP and R-INLA.

  a   64 x 64 bins, 3.5 / 35 / 350 expected events per bin, 20 seeds     (settings of exp1a.py)
  b   grids 32 ... 512, 3.5 expected events per bin, 5 seeds              (settings of exp1b.py)
Truths, scores and helpers: see exp1a.py.

Outputs, in experiments/E1/output/ (rewritten after every fit, so partial runs are kept):
    exp1a_forward_runs.csv, exp1a_forward_summary.csv
    exp1b_forward_runs.csv, exp1b_forward_summary.csv
The rows have the same columns as exp1a_* and exp1b_*, so they can be concatenated with them.

Run:  python experiments/E1/exp1_forward.py          (both parts)
      python experiments/E1/exp1_forward.py a        (one part)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)

import exp1a
import exp1b
from exp1a import Bins, hat_basis, truths, budget, OUT, simulate, run_one, save, warm_up

method = "DFD-CP (forward)"


def part_a():
    bins, basis = Bins(exp1a.n_bins), hat_basis(exp1a.n_bins + 1)
    rows = []
    for truth in truths:
        for epb in exp1a.events_per_bin:
            for seed in exp1a.seeds:
                y, Lam, y_new = simulate(truth, bins, seed, epb)
                row = dict(truth=truth, events_per_bin=epb, n_bins=exp1a.n_bins, seed=seed, method=method)
                row, msg = run_one(row, method, bins, basis, y, Lam, y_new, seed)
                rows.append(row)
                print(f"a  {truth:8s} {epb:6.1f}/bin seed {seed:2d}  {msg}", flush=True)
                save(rows, "exp1a_forward", ["truth", "events_per_bin"])
    return save(rows, "exp1a_forward", ["truth", "events_per_bin"])[1]


def part_b():
    keys = ["truth", "n_bins", "p"]
    rows = []
    for truth in truths:
        active = True
        for n in exp1b.grid_sizes:
            bins, basis = Bins(n), hat_basis(n + 1)
            for seed in exp1b.seeds:
                row = dict(truth=truth, n_bins=n, p=basis.p, seed=seed, method=method)
                if not active:
                    rows.append({**row, "status": "skipped"})
                    continue
                y, Lam, y_new = simulate(truth, bins, seed, exp1b.events_per_bin)
                row, msg = run_one(row, method, bins, basis, y, Lam, y_new, seed)
                rows.append(row)
                print(f"b  {truth:8s} {n:4d}x{n:<4d} p={basis.p:<7,d} seed {seed}  {msg}", flush=True)
                save(rows, "exp1b_forward", keys)
            if any(r["n_bins"] == n and r["truth"] == truth and
                   (r["status"] == "timeout" or r.get("time_total", 0) > budget) for r in rows):
                active = False
                print(f"over budget at {n}x{n} ({truth}): not run on larger grids", flush=True)
    return save(rows, "exp1b_forward", keys)[1]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    parts = sys.argv[1:] or ["a", "b"]
    warm_up([method])
    cols = ["method", "time_compute", "RMSE", "NLPD", "coverage", "cov_low", "cov_mid", "cov_high"]
    if "a" in parts:
        print(part_a()[["truth", "events_per_bin"] + cols].round(3).to_string(index=False))
    if "b" in parts:
        print(part_b()[["truth", "n_bins", "p"] + cols].round(3).to_string(index=False))
