"""Figure 1 data: one LGCP dataset on a fine grid, fitted by DFD-CP and R-INLA (plug-in hyperparameters).

Same simulation and methods as exp1b.py (LGCP truth, range 0.3, sigma 1), on 256 x 256 bins with 0.7 expected events
per bin (sparse, so that the counts are visibly noisy), seed 0.
Saves the true relative intensity, the counts, each method's posterior median of the relative intensity, its compute
time and RMSE, to experiments/E1/output/fig1_maps.npz.  The figure is drawn by paper/make_figures.py.

Run from the repository root:   python experiments/E1/fig1.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)

import numpy as np

from exp1a import Bins, hat_basis, OUT, available, simulate, fit, score, warm_up, exposure

n_bins, events_per_bin, seed, truth = 256, 0.7, 0, "lgcp"
keys = {"DFD-CP": "dfd", "R-INLA (eb)": "inla"}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    methods = available(list(keys))
    warm_up(methods)

    bins, basis = Bins(n_bins), hat_basis(n_bins + 1)
    y, Lam, y_new = simulate(truth, bins, seed, events_per_bin)
    rate_true = Lam / np.asarray(exposure(y, bins))
    out = dict(n=n_bins, rate_true=rate_true, y=y)
    for method in methods:
        f, info = fit(method, bins, basis, y, seed)
        s = score(f, rate_true, y_new)
        out.update({f"{keys[method]}_med": np.asarray(f.rate_interval(0.95)[1]),
                    f"{keys[method]}_time": info["time_compute"], f"{keys[method]}_rmse": s["RMSE"]})
        print(f"{method:12s} time {info['time_compute']:7.2f}s  RMSE {s['RMSE']:.3f}  NLPD {s['NLPD']:.3f}  "
              f"coverage {s['coverage']:.3f}", flush=True)
    np.savez(os.path.join(OUT, "fig1_maps.npz"), **out)
