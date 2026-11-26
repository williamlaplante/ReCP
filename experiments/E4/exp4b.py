"""Experiment 4b: bei with covariates, elevation and slope (the norm of the elevation gradient), the standard
covariates of this pattern (spatstat.data::bei.extra; Moller & Waagepetersen).

Same pattern, grids (50 x 25, 100 x 50, 200 x 100 bins), thinning splits and seeds as experiments/E2/exp2a.py, so that
the held-out NLPDs can be set against those of the same methods without covariates (exp4_summary.py).  DFD-CP is
tuned as in E2 (two starting standard deviations, 0.5 and 2).  Covariates: the average over each bin of the bilinear
interpolation of the bei.extra images (5 m pixels), standardised over the bins by each method.

Outputs, in experiments/E4/output/:  exp4b_bei_<n1>_{full,cv_runs,cv_summary}.csv, exp4b_bei_<n1>_{maps,split_maps}.npz
(see covfit.run).  The full-fit rows hold each method's coefficients and average partial effects with 95% intervals.

Run (from the repo root, after  Rscript experiments/E2/get_data.R  and  Rscript experiments/E4/get_data.R):
    python experiments/E4/exp4b.py                    both methods, all three grids, 10 splits (~10 min)
    python experiments/E4/exp4b.py --only DFD-CP      one method (the other's rows are kept)
"""
import os
import sys
import shutil
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)

import numpy as np
import pandas as pd

import covfit
from exp2a import load, DATA as DATA_E2

methods = ["DFD-CP", "R-INLA (eb)"]
NAMES = ["elev", "grad"]
GRIDS = [50, 100, 200]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=methods)
    ap.add_argument("--grids", nargs="+", type=int, default=GRIDS)
    ap.add_argument("--n_cv", type=int, default=10)
    ap.add_argument("--budget", type=float, default=600.0)
    args = ap.parse_args()
    todo = list(args.only or methods)
    if shutil.which("Rscript") is None:
        print("Rscript not found: running DFD-CP only", flush=True)
        todo = [m for m in todo if not m.startswith("R-INLA")]
    keep = [m for m in methods if m not in todo] if args.only else None

    cov = pd.read_csv(os.path.join(HERE, "data", "bei_covariates.csv"))
    fns = [covfit.grid_interpolator(cov, nm) for nm in NAMES]
    w = pd.read_csv(os.path.join(DATA_E2, "bei_window.csv"))[["x", "y"]].to_numpy()
    origin, scale = w.min(axis=0), (w.max(axis=0) - w.min(axis=0)).max()          # as data.bin_pattern
    for n1 in args.grids:
        y, bins, basis = load("bei", n1)
        X = covfit.bin_average(bins, origin, scale, fns)
        covfit.run(f"exp4b_bei_{n1}", "bei", y, bins, basis, X, NAMES, todo, range(args.n_cv), args.budget,
                   dict(sigma0=(0.5, 2.0)), keep=keep)
