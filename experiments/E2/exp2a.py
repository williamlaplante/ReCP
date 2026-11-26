"""Experiment 2a: DFD-CP and R-INLA on the bei point pattern (no truth), scored on held-out counts.
(exp2b.py and exp2c.py run the same protocol on lansing and gorillas, with the helpers here.)

bei: Beilschmiedia pendula trees, Barro Colorado Island, 1000 x 500 m (spatstat.data, exported by get_data.R).
Binned at three resolutions (n1 square bins along the longer side; bins outside the window are masked).
At each resolution:
  full fit       every method on all the counts: maps (posterior median and 95% interval of the relative rate),
                 hyperparameters, time.
  thinning CV    10 outer splits  y = y_fit + y_eval,  y_fit ~ Bin(y, q_out)  (seeds independent of DFD-CP's own tuning
                 split).  Fit on y_fit, forecast y_eval ~ Pois(s e_k r_k) with s = (1 - q_out) / q_out, and score it on
                 the bins inside the window: log score per bin, 95% predictive-interval coverage of the counts,
                 randomised PIT (10-bin histogram), squared error of the predictive mean, time.
Every fit gets the same time budget; a method over budget at a resolution is not run at larger ones (status "skipped").

Outputs, in experiments/E2/output/ (rewritten after every fit, so partial runs are kept):
    exp2a_full.csv          one row per (resolution, method): full-data fit
    exp2a_cv_runs.csv       one row per (resolution, split, method)
    exp2a_cv_summary.csv    mean and standard error over splits
    maps_bei_<n1>.npz       full-fit maps (bins, frac, and lo / median / hi per method)
Look at them with view_run.ipynb.

Run:  Rscript experiments/E2/get_data.R   (once),   then   python experiments/E2/exp2a.py
      python experiments/E2/exp2a.py --only DFD-CP    reruns DFD-CP only, keeping the other methods' results.
"""
import os
import sys
import shutil
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))

import numpy as np
import pandas as pd

from basis import hat_basis
from data import bin_pattern
from inference import DFDCP, RINLA


# ---------------------------------------------------------------- settings (shared with exp2b.py)
n_cv = 10                                                       # outer thinning splits
q_out = 0.8                                                     # fraction kept for fitting
budget = 600.0                                                  # seconds per fit
TIME_OUTLIER = 5.0                                              # a fit > 5x the median time of the others: stalled

methods = ["DFD-CP", "R-INLA (eb)", "R-INLA (auto)"]
EXTRA = ["SVGP"]                                                # run only on request:  --only SVGP  (16 Nov 2026)
keys = {"DFD-CP": "dfd", "R-INLA (eb)": "inla_eb", "R-INLA (auto)": "inla_auto", "SVGP": "svgp"}   # names in the map files

DATA, OUT = os.path.join(HERE, "data"), os.path.join(HERE, "output")
METRICS = ["log_score", "pred_coverage", "sq_err", "time_compute", "time_total"] + [f"pit{i}" for i in range(10)]


# ---------------------------------------------------------------- helpers (shared with exp2b.py)
def load(name, n1):
    """Counts y, Bins (masked to the window) and the hat basis on its nodes."""
    pts = pd.read_csv(os.path.join(DATA, f"{name}_points.csv"))[["x", "y"]].to_numpy()
    w = pd.read_csv(os.path.join(DATA, f"{name}_window.csv"))
    rings = [g[["x", "y"]].to_numpy() for _, g in w.groupby("ring")]
    y, bins, _ = bin_pattern(pts, n1, rings)
    return y, bins, hat_basis(bins.n1 + 1, bins.n2 + 1, bins.extent)


def fit(method, bins, basis, y, seed):
    """Fit one method; return it and its timings / hyperparameters (as in E1)."""
    if method == "SVGP":                                        # inference/svgp.py (needs gpytorch); 32 x 32 inducing points
        from inference.svgp import SVGP
        try:
            f = SVGP(bins, seed=seed, timeout=budget).fit(y)
        except TimeoutError:
            raise subprocess.TimeoutExpired("SVGP", budget)
        return f, dict(time_compute=f.t_fit, time_total=f.t_fit, range=f.range, sigma=f.sigma, n_iter=f.n_iter,
                       converged=f.converged, hit_budget=f.hit_budget, n_inducing=f.n_inducing)
    if method == "DFD-CP":
        f = DFDCP(basis, bins, seed=seed).fit(y, sigma0=(0.5, 2.0))   # two starting values of sigma (real data: several optima)
        return f, dict(time_compute=f.t_fit, time_total=f.t_fit, range=f.range, sigma=f.sigma, c=f.c_typical, version=f.version,
                       at_bound=f.at_bound)
    f = RINLA(bins, n_nodes=basis.shape, int_strategy="eb" if "eb" in method else "auto", timeout=budget).fit(y)
    return f, dict(time_compute=f.t_run, time_total=f.t_total,
                   range=f.hyper.loc["Range for s", "mean"], sigma=f.hyper.loc["Stdev for s", "mean"])


def score(f, y_eval, scale, obs, seed):
    """Held-out scores on the bins inside the window."""
    lp = f.predictive_logpmf(y_eval, scale=scale)[obs]
    lo, hi = (v[obs] for v in f.predictive_interval(0.95, scale=scale))
    R, w = f.rate_nodes()
    mean = scale * np.asarray(f.e)[obs] * (R[obs] @ w)
    pit = np.histogram(f.predictive_pit(y_eval, scale=scale, seed=seed)[obs], bins=10, range=(0, 1))[0] / obs.sum()
    ye = y_eval[obs]
    return dict(log_score=lp.mean(), pred_coverage=np.mean((ye >= lo) & (ye <= hi)), sq_err=np.mean((ye - mean) ** 2),
                **{f"pit{i}": v for i, v in enumerate(pit)})


def attempt(row, method, bins, basis, y, seed):
    """Fit, catching time-outs and errors."""
    try:
        f, info = fit(method, bins, basis, y, seed)
        row.update(status="ok", **info)
        return f, row
    except subprocess.TimeoutExpired:
        row.update(status="timeout")
    except Exception as err:                                                       # record and keep going
        row.update(status="error", error=repr(err))
    return None, row


def flag_time_outliers(runs, keys):
    """time_outlier: a fit whose compute time exceeds TIME_OUTLIER times the median of the other fits of the same method
    on the same grid.  Such fits stalled (the machine slept or throttled: both methods show them, at random splits); their
    scores are kept, but their times are left out of the summaries."""
    runs = runs.copy()
    runs["time_outlier"] = False
    ok = runs["status"] == "ok"
    for _, idx in runs[ok].groupby(keys).groups.items():
        t = runs.loc[idx, "time_compute"]
        for i in idx:
            others = t.drop(i)
            if len(others) and t[i] > TIME_OUTLIER * others.median():
                runs.loc[i, "time_outlier"] = True
    return runs


def save(tag, full, cv):
    pd.DataFrame(full).to_csv(os.path.join(OUT, f"{tag}_full.csv"), index=False)
    runs = pd.DataFrame(cv)
    keys = ["dataset", "n1", "n2", "K_inside", "events", "method"]
    if "status" in runs and (runs["status"] == "ok").any():
        runs = flag_time_outliers(runs, keys)
    runs.to_csv(os.path.join(OUT, f"{tag}_cv_runs.csv"), index=False)
    if "status" in runs and (runs["status"] == "ok").any():
        ok = runs[runs["status"] == "ok"].copy()
        ok.loc[ok["time_outlier"], ["time_compute", "time_total"]] = np.nan          # times of stalled fits: not used
        g = ok.groupby(keys, sort=False)[[c for c in METRICS if c in ok]]
        summary = g.mean().join(g.std() / np.sqrt(g.count()), rsuffix="_se").join(g.size().rename("n_splits"))
        summary = summary.join(ok.groupby(keys, sort=False)["time_outlier"].sum().rename("n_time_outliers")).reset_index()
        summary.to_csv(os.path.join(OUT, f"{tag}_cv_summary.csv"), index=False)


def run(tag, name, resolutions):
    """The whole protocol on one dataset.  --only <method> ...: rerun those methods, keeping the others' results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=methods + EXTRA, help="methods to (re)run; the other methods' results are kept")
    ap.add_argument("--res", nargs="+", type=int, help="only these resolutions (bins along the longer side)")
    ap.add_argument("--budget", type=float, help=f"seconds per fit (default {budget:.0f})")
    ap.add_argument("--no-full", action="store_true", help="skip the full-data fits (maps); thinning splits only")
    ap.add_argument("--splits", type=int, help=f"number of thinning splits (default {n_cv}; the first ones, same seeds)")
    args = ap.parse_args()
    if args.budget:
        globals()["budget"] = args.budget                       # read by fit() and the over-budget check
    if args.res:
        resolutions = [n for n in resolutions if n in args.res]
    os.makedirs(OUT, exist_ok=True)
    todo = list(args.only or methods)
    if shutil.which("Rscript") is None:
        print("Rscript not found: running DFD-CP only", flush=True)
        todo = [m for m in todo if not m.startswith("R-INLA")]

    # Results kept from earlier runs (methods not rerun)
    full, cv = [], []
    if args.only:
        for lst, f in [(full, "full"), (cv, "cv_runs")]:
            path = os.path.join(OUT, f"{tag}_{f}.csv")
            if os.path.exists(path):
                old = pd.read_csv(path)
                rerun = old["method"].isin(todo) & (old["n1"].isin(resolutions) if args.res else True)
                lst += old[~rerun].to_dict("records")

    # Warm-up (first call pays disk / library loading), not recorded
    y, bins, basis = load(name, 20)
    for method in todo:
        fit(method, bins, basis, y, 0)

    active = list(todo)
    for n1 in resolutions:
        y, bins, basis = load(name, n1)
        obs = bins.frac > 0
        info = dict(dataset=name, n1=bins.n1, n2=bins.n2, K_inside=int(obs.sum()), events=int(y.sum()))
        print(f"\n{name} {bins.n1}x{bins.n2}: {info['K_inside']} bins inside the window, {info['events']} events", flush=True)

        # Full-data fit: maps (kept arrays of methods not rerun are carried over)
        path = os.path.join(OUT, f"maps_{name}_{bins.n1}.npz")
        maps = dict(np.load(path)) if args.only and os.path.exists(path) else {}
        maps.update(n1=bins.n1, n2=bins.n2, extent=np.array(bins.extent), frac=bins.frac, y=y)
        for method in todo:
            row = {**info, "method": method}
            if method not in active or args.no_full:
                full.append({**row, "status": "skipped"})
                continue
            f, row = attempt(row, method, bins, basis, y, 0)
            full.append(row)
            if f is not None:
                lo, med, hi = (np.asarray(v) for v in f.rate_interval(0.95))
                maps.update({f"{keys[method]}_lo": lo, f"{keys[method]}_med": med, f"{keys[method]}_hi": hi})
            print(f"  full fit     {method:14s}  {row['status']}" + (f"  time {row['time_compute']:7.2f}s" if f else ""), flush=True)
            save(tag, full, cv)
        np.savez(path, **maps)

        # Thinning cross-validation
        scale = (1 - q_out) / q_out
        for split in range(args.splits or n_cv):
            rng = np.random.default_rng(10_000 + split)
            y_fit = rng.binomial(y.astype(int), q_out).astype(float)
            y_eval = y - y_fit
            for method in todo:
                row = {**info, "split": split, "method": method}
                if method not in active:
                    cv.append({**row, "status": "skipped"})
                    continue
                f, row = attempt(row, method, bins, basis, y_fit, split)
                if f is not None:
                    row.update(score(f, y_eval, scale, obs, split))
                    msg = f"time {row['time_compute']:7.2f}s  log score {row['log_score']:.4f}"
                else:
                    msg = row["status"]
                cv.append(row)
                print(f"  split {split:2d}     {method:14s}  {msg}", flush=True)
                save(tag, full, cv)

        # Drop methods that went over budget at this resolution
        for method in list(active):
            rows = [r for r in full + cv if r["n1"] == bins.n1 and r["method"] == method]
            if any(r["status"] == "timeout" or r.get("time_total", 0) > budget for r in rows):
                active.remove(method)
                print(f"{method} over budget at {bins.n1}x{bins.n2}: not run at larger resolutions", flush=True)

    save(tag, full, cv)
    s = pd.read_csv(os.path.join(OUT, f"{tag}_cv_summary.csv"))
    print(s[["dataset", "n1", "n2", "method", "log_score", "log_score_se", "time_compute"]].round(4).to_string(index=False))


if __name__ == "__main__":
    run("exp2a", "bei", [50, 100, 200])
