"""Experiment 3 (v10: maps and marginals of every fit saved, splits included): DFD-CP and R-INLA on the full Barro Colorado Island (BCI) 50-ha plot, on fine grids.

Data: all live trees (or one species) of census 6 (2005-06) of the BCI plot (Condit et al. 2019, doi:10.15146/5xcp-0d46),
1000 x 500 m, converted by get_data.R.  This is the plot and census of Sorbye et al. (2019, JRSS C), who fitted
two species with R-INLA on 10 m and 5 m grids.  Here the grid is 500 x 250 (2 m bins, 125,000 bins) or
1000 x 500 (1 m bins, 500,000 bins), one grid per call, so that the two can be run (and crash) separately.
Coordinates are rescaled by 1/1000 (the longer side has length 1), as for the spatstat patterns of E2.

Protocol and scores as in experiments/E2/exp2a.py (whose helpers are used):
  full fit       each method on all the counts: maps (posterior median and 95% interval of the relative rate), time.
  thinning CV    n_cv splits  y = y_fit + y_eval,  y_fit ~ Bin(y, 0.8): fit on y_fit, score the forecast of y_eval
                 (log score per bin, 95% predictive-interval coverage, randomised PIT, squared error), time.
Methods: DFD-CP and R-INLA with plug-in hyperparameters ("eb"); R-INLA integrating over them ("auto") is left out,
as it exceeded the budget already at 384 x 384 bins (exp1b).  Each fit has a time budget (--budget, default 600 s);
a method whose full fit exceeds it is not run on the splits.
DFD-CP's tuning starts at a range of --range0 metres (default 50 m) instead of its default (0.2 x the diameter of the
region, about 224 m here): from the default start, L-BFGS-B stops at a poorer local optimum of the tuning objective
(range about 140 m), while starts from 5 to 140 m all reach the better one (range about 9.5 m).
Its standard deviation starts at --sigma0 (default one start, 0.5, the default of DFD-CP; E2 also starts at 2).

Outputs, in experiments/E3/output/ (rewritten after every fit, so partial runs are kept), <tag> = exp3_<pattern>_<n1>x<n2>:
    <tag>_full.csv          one row per method: full-data fit
    <tag>_cv_runs.csv       one row per (split, method)
    <tag>_cv_summary.csv    mean and standard error over splits
    <tag>_maps.npz          full-fit maps: counts y; per method <key>_lo / _med / _hi (95% interval and median of the
                            relative rate) and <key>_mean / _var (posterior marginals: of z for DFD-CP, with <key>_c its
                            offset; of eta = log relative rate for R-INLA), from which any other summary can be computed
    <tag>_split_maps.npz    the same for every thinning-split fit, as float32: <key>_s<split>_med / _mean / _var
                            (and <key>_s<split>_c), so that no fit has to be rerun to draw it

Run (from the repo root, after Rscript experiments/E3/get_data.R):
    python experiments/E3/exp3.py --grid 500x250
    python experiments/E3/exp3.py --grid 1000x500
    python experiments/E3/exp3.py --grid 1000x500 --only DFD-CP            one method only (the other's rows are kept)
    python experiments/E3/exp3.py --grid 1000x500 --only "R-INLA (eb)" --n_cv 0 --budget inf
                                                                            R-INLA's full fit only, without time limit
                                                                            (its maps; its split results are kept)
    python experiments/E3/exp3.py --grid 1000x500 --inla_timing             one R-INLA (eb) fit, without time limit, on
                                                                            thinning split 1 only (no full fit): its time
                                                                            and held-out score, comparable with DFD-CP's
                                                                            on the same split (other results are kept)
    --pattern <species code> fits one species (e.g. hybapr, faraoc) instead of all live trees.
"""
import os
import sys
import shutil
import argparse
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(os.path.join(HERE, "../E2"))

import numpy as np
import pandas as pd

from basis import hat_basis
from data import Bins
import exp2a
from exp2a import score, attempt, q_out, keys, METRICS        # same protocol and scores as the spatstat patterns
from inference import DFDCP

methods = ["DFD-CP", "R-INLA (eb)"]
census = 6                                                      # 2005-06, as in Sorbye et al. (2019)
plot_size = (1000.0, 500.0)                                     # metres
DATA, OUT = os.path.join(HERE, "data"), os.path.join(HERE, "output")
T0 = time.time()


def log(msg):
    """Progress line: wall-clock time, time since the start, message (follow with  tail -f <log file>)."""
    m, s = divmod(int(time.time() - T0), 60)
    print(f"[{time.strftime('%H:%M:%S')} | {m:3d}:{s:02d} elapsed] {msg}", flush=True)


class Heartbeat:
    """While a fit runs, print a line every `every` seconds, so that long fits show they are still running."""

    def __init__(self, label, every=60):
        self.label, self.every, self.stop = label, every, threading.Event()

    def _beat(self):
        while not self.stop.wait(self.every):
            log(f"    ... {self.label} still running ({time.time() - self.t:.0f} s so far)")

    def __enter__(self):
        self.t = time.time()
        threading.Thread(target=self._beat, daemon=True).start()

    def __exit__(self, *exc):
        self.stop.set()


def load(n1, n2, pattern="all"):
    """Counts y of the live trees of census 6 (all species, or one species code) on n1 x n2 bins over the plot,
    rescaled to [0, 1] x [0, 0.5]; the Bins and the hat basis on their corners."""
    d = pd.read_csv(os.path.join(DATA, f"bci_census{census}.csv"), usecols=["sp", "gx", "gy", "status"])
    d = d[(d["status"] == "A") & d["gx"].notna() & d["gy"].notna()]
    if pattern != "all":
        d = d[d["sp"] == pattern]
    w, h = plot_size
    bins = Bins(n1, n2, (0.0, 1.0, 0.0, h / w))
    pts = d[["gx", "gy"]].to_numpy() / w
    y = np.bincount(bins.index(pts), minlength=bins.K).astype(float)
    return y, bins, hat_basis(n1 + 1, n2 + 1, bins.extent)


def make_fit(range0_m, sigma0):
    """exp2a.fit, with DFD-CP's tuning started at a range of range0_m metres (rescaled by 1/1000) and at the
    standard deviation(s) sigma0 (the best optimum is kept)."""
    def fit(method, bins, basis, y, seed):
        if method == "DFD-CP":
            f = DFDCP(basis, bins, seed=seed).fit(y, range0=range0_m / plot_size[0], sigma0=tuple(sigma0))
            return f, dict(time_compute=f.t_fit, time_total=f.t_fit, range=f.range, sigma=f.sigma, c=f.c_typical,
                           version=f.version, range0=range0_m / plot_size[0],
                           sigma0=" ".join(f"{s:g}" for s in sigma0),
                           # optimiser steps: stage 1 (plug-in warm-up; best sigma start only) and stage 2 (predictive)
                           nit_plugin=f.opt_plugin.nit, nfev_plugin=f.opt_plugin.nfev,
                           range_plugin=float(np.exp(f.opt_plugin.x[0])), sigma_plugin=float(np.exp(f.opt_plugin.x[1])),
                           nit_pred=f.opt.nit if f.opt is not f.opt_plugin else 0,
                           nfev_pred=f.opt.nfev if f.opt is not f.opt_plugin else 0,
                           # why L-BFGS-B stopped (scipy's message), stage 1 and stage 2
                           stop_plugin=str(f.opt_plugin.message),
                           stop_pred=str(f.opt.message) if f.opt is not f.opt_plugin else "")
        return exp2a_fit(method, bins, basis, y, seed)
    return fit


exp2a_fit = exp2a.fit                                           # R-INLA, and DFD-CP with the default start


def arrays(f, method, prefix, full=True):
    """Marginal summaries of a fit, for the map files (prefix: "<key>" or "<key>_s<split>"); a failure here is
    reported and leaves the fit's scores intact."""
    try:
        return _arrays(f, method, prefix, full)
    except Exception as err:
        log(f"    WARNING: maps of {prefix} not saved: {err!r}")
        return {}


def _arrays(f, method, prefix, full):
    lo, med, hi = (np.ravel(np.asarray(v)) for v in f.rate_interval(0.95))
    mean, var = (np.ravel(np.asarray(v)) for v in f.marginals())
    out = dict(med=med, mean=mean, var=var, **(dict(lo=lo, hi=hi) if full else {}))
    out = {f"{prefix}_{k}": (v if full else v.astype(np.float32)) for k, v in out.items()}
    if method == "DFD-CP":
        out[f"{prefix}_c"] = np.array(f.c)
    return out


def save(tag, full, cv):
    pd.DataFrame(full).to_csv(os.path.join(OUT, f"{tag}_full.csv"), index=False)
    runs = pd.DataFrame(cv)
    runs.to_csv(os.path.join(OUT, f"{tag}_cv_runs.csv"), index=False)
    if "status" in runs and (runs["status"] == "ok").any():
        ok = runs[runs["status"] == "ok"]
        g = ok.groupby(["pattern", "n1", "n2", "K", "events", "method"], sort=False)[[c for c in METRICS if c in ok]]
        summary = g.mean().join(g.std() / np.sqrt(g.count()), rsuffix="_se").join(g.size().rename("n_splits")).reset_index()
        summary.to_csv(os.path.join(OUT, f"{tag}_cv_summary.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True, help="n1xn2 bins, e.g. 500x250 (2 m bins) or 1000x500 (1 m bins)")
    ap.add_argument("--only", nargs="+", choices=methods, help="methods to (re)run; the other methods' results are kept")
    ap.add_argument("--pattern", default="all", help='"all" live trees (default) or one species code, e.g. hybapr')
    ap.add_argument("--n_cv", type=int, default=10, help="thinning splits (0: full fit only)")
    ap.add_argument("--budget", type=float, default=600.0, help="seconds per fit")
    ap.add_argument("--range0", type=float, default=50.0, help="starting range of DFD-CP's tuning, in metres")
    ap.add_argument("--sigma0", type=float, nargs="+", default=[0.5], help="starting standard deviation(s) of DFD-CP's tuning")
    ap.add_argument("--inla_timing", action="store_true",
                    help="one R-INLA (eb) fit without time limit, on thinning split 1 only (no full fit): its time and "
                         "held-out score; the other results of this grid (full fits, other splits, DFD-CP) are kept")
    args = ap.parse_args()
    n1, n2 = (int(v) for v in args.grid.lower().split("x"))
    splits = list(range(args.n_cv))
    skip_full = args.inla_timing
    if args.inla_timing:
        args.only, args.budget, splits = ["R-INLA (eb)"], float("inf"), [0]

    exp2a.budget = None if np.isinf(args.budget) else args.budget   # exp2a.fit reads it for R-INLA; None: no limit
    exp2a.fit = fit = make_fit(args.range0, args.sigma0)                     # used by attempt() as well

    os.makedirs(OUT, exist_ok=True)
    tag = f"exp3_{args.pattern}_{n1}x{n2}"
    todo = list(args.only or methods)
    if shutil.which("Rscript") is None:
        print("Rscript not found: running DFD-CP only", flush=True)
        todo = [m for m in todo if not m.startswith("R-INLA")]

    # Results kept from earlier runs (methods not rerun; with --inla_timing, all full fits and the other splits too)
    full, cv = [], []
    if args.only:
        for lst, f in [(full, "full"), (cv, "cv_runs")]:
            path = os.path.join(OUT, f"{tag}_{f}.csv")
            if os.path.exists(path) and os.path.getsize(path) > 1:     # an --n_cv 0 run leaves an empty cv file
                old = pd.read_csv(path)
                keep = ~old["method"].isin(todo)               # other methods' results
                if f == "full":
                    keep |= skip_full                          # full fits not rerun
                else:
                    keep |= ~old["split"].isin(splits)         # splits not rerun (e.g. --n_cv 0 keeps all of them)
                lst += old[keep].to_dict("records")

    # Warm-up (first call pays disk / library loading), not recorded
    log(f"warm-up: one small fit per method ({', '.join(todo)})")
    y, bins, basis = load(20, 10, args.pattern)
    for method in todo:
        fit(method, bins, basis, y, 0)

    log(f"loading and binning the data on {n1}x{n2} bins")
    y, bins, basis = load(n1, n2, args.pattern)
    obs = np.ones(bins.K, dtype=bool)                           # the plot is a rectangle: every bin is inside
    info = dict(pattern=args.pattern, n1=n1, n2=n2, K=bins.K, events=int(y.sum()))
    print(f"\nBCI census {census}, {args.pattern}: {n1}x{n2} bins ({plot_size[0] / n1:g} m), {info['events']} trees, "
          f"{y.mean():.3f} per bin on average, {np.mean(y == 0):.1%} of bins empty, budget {args.budget:g} s", flush=True)

    # Fits planned: one full fit and the splits per method (fewer if a full fit exceeds the budget)
    n_total, n_done = len(todo) * ((0 if skip_full else 1) + len(splits)), 0

    # Full-data fit: maps (kept arrays of methods not rerun are carried over)
    path = os.path.join(OUT, f"{tag}_maps.npz")
    maps = dict(np.load(path)) if args.only and os.path.exists(path) else {}
    maps.update(n1=n1, n2=n2, extent=np.array(bins.extent), y=y)
    active = list(todo) if skip_full else []
    for method in ([] if skip_full else todo):
        row = {**info, "method": method}
        log(f"fit {n_done + 1}/{n_total}: {method}, full data")
        with Heartbeat(method):
            f, row = attempt(row, method, bins, basis, y, 0)
        n_done += 1
        full.append(row)
        if f is not None:
            maps.update(arrays(f, method, keys[method]))
            if row.get("time_total", 0) <= args.budget:
                active.append(method)
        print(f"  full fit     {method:14s}  {row['status']}" + (f"  time {row['time_compute']:7.2f}s" if f else ""), flush=True)
        save(tag, full, cv)
        np.savez(path, **maps)
    for method in todo:
        if method not in active:
            n_total -= len(splits)
            log(f"{method}: full fit not within the budget, not run on the splits")

    # Thinning cross-validation (same splits as E2: seeds 10000 + split); maps of every split fit kept as well
    scale = (1 - q_out) / q_out
    path_s = os.path.join(OUT, f"{tag}_split_maps.npz")
    split_maps = dict(np.load(path_s)) if args.only and os.path.exists(path_s) else {}
    for split in splits:
        rng = np.random.default_rng(10_000 + split)
        y_fit = rng.binomial(y.astype(int), q_out).astype(float)
        y_eval = y - y_fit
        for method in todo:
            row = {**info, "split": split, "method": method}
            if method not in active:
                cv.append({**row, "status": "skipped"})
                continue
            log(f"fit {n_done + 1}/{n_total}: {method}, thinning split {split + 1}")
            with Heartbeat(method):
                f, row = attempt(row, method, bins, basis, y_fit, split)
            n_done += 1
            if f is not None:
                row.update(score(f, y_eval, scale, obs, split))
                split_maps.update(arrays(f, method, f"{keys[method]}_s{split}", full=False))
                np.savez(path_s, n1=n1, n2=n2, **{k: v for k, v in split_maps.items() if k not in ("n1", "n2")})
                msg = f"time {row['time_compute']:7.2f}s  log score {row['log_score']:.4f}"
            else:
                msg = row["status"]
            cv.append(row)
            print(f"  split {split:2d}     {method:14s}  {msg}", flush=True)
            save(tag, full, cv)

    save(tag, full, cv)
    log("done")
    if skip_full:                                               # the timed split, next to the other methods' fits of it
        r = pd.DataFrame(cv)
        r = r[r["split"].isin(splits) & (r["status"] == "ok")]
        r = r.assign(NLPD=-r["log_score"])[["split", "method", "time_compute", "NLPD", "pred_coverage"]]
        print(r.round(4).to_string(index=False))
    s = os.path.join(OUT, f"{tag}_cv_summary.csv")
    if os.path.exists(s):
        s = pd.read_csv(s)
        print(s[["pattern", "n1", "n2", "method", "log_score", "log_score_se", "pred_coverage", "time_compute"]]
              .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
