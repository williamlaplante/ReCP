"""Experiment 4c: the two most abundant species of the Barro Colorado Island plot with covariates, elevation and
slope (the norm of the elevation gradient), the topographic covariates of Sorbye et al. (2019) on this plot.

Same data, species, grids, thinning splits and seeds as experiments/E3/exp3.py, so that the held-out NLPDs can be set
against those of the same methods without covariates (exp4_summary.py); DFD-CP's tuning starts at 50 m, as there.
Covariates: elevation from experiments/E3/data/BCIelev.tsv (5 m grid; Condit et al. 2019), slope from it by central
differences (covfit.slope); each averaged over each bin (bilinear interpolation, 4 x 4 points per bin).

Outputs, in experiments/E4/output/:  exp4c_<species>_<n1>x<n2>_{full,cv_runs,cv_summary}.csv and _{maps,split_maps}.npz.

Run (from the repo root):
    python experiments/E4/exp4c.py --pattern hybapr --grid 500x250 --budget 1800        full fit + 10 splits (~1 h)
    python experiments/E4/exp4c.py --pattern faraoc --grid 500x250 --budget 1800
    python experiments/E4/exp4c.py --pattern hybapr --grid 1000x500 --n_cv 0 --budget inf   full fits only (~80 min)
    python experiments/E4/exp4c.py --pattern faraoc --grid 1000x500 --n_cv 0 --budget inf
    --only DFD-CP / --only "R-INLA (eb)": one method (the other's rows are kept)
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
import exp3

methods = ["DFD-CP", "R-INLA (eb)"]
NAMES = ["elev", "slope"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", required=True, help="species code, e.g. hybapr or faraoc")
    ap.add_argument("--grid", required=True, help="n1xn2 bins, e.g. 500x250 (2 m) or 1000x500 (1 m)")
    ap.add_argument("--only", nargs="+", choices=methods)
    ap.add_argument("--n_cv", type=int, default=10)
    ap.add_argument("--budget", type=float, default=1800.0, help="seconds per fit (inf: no limit)")
    args = ap.parse_args()
    n1, n2 = (int(v) for v in args.grid.lower().split("x"))
    todo = list(args.only or methods)
    if shutil.which("Rscript") is None:
        print("Rscript not found: running DFD-CP only", flush=True)
        todo = [m for m in todo if not m.startswith("R-INLA")]
    keep = [m for m in methods if m not in todo] if args.only else None
    budget = None if np.isinf(args.budget) else args.budget

    elev = pd.read_csv(os.path.join(exp3.DATA, "BCIelev.tsv"), sep="\t")
    fns = [covfit.grid_interpolator(elev, "elev"), covfit.grid_interpolator(covfit.slope(elev), "slope")]
    y, bins, basis = exp3.load(n1, n2, args.pattern)
    X = covfit.bin_average(bins, (0.0, 0.0), exp3.plot_size[0], fns)                 # coordinates / 1000, as exp3.load
    covfit.run(f"exp4c_{args.pattern}_{n1}x{n2}", args.pattern, y, bins, basis, X, NAMES, todo, range(args.n_cv),
               budget, dict(range0=50 / exp3.plot_size[0], sigma0=(0.5,)), keep=keep)
