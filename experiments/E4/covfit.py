"""Experiment 4 (covariates), shared helpers: covariates per bin, fits with covariates, and the held-out protocol.

Covariates enter each method's own linear predictor:
    DFD-CP   z_k = (A theta)_k + x_k^T beta   (scale of z = 1 / (r + c); inference/dfd.py, X=...)
    R-INLA   log r_k = b0 + x_k^T beta + s(x_k)   (inference/rinla, X=...)
Both standardise each covariate over the bins inside the window, so beta is per standard deviation.  The two betas
have different meanings; they are compared through the average partial effect on the log intensity,
    APE_j = (1/K) sum_k d log Lambda_k / d x_kj   (bins inside the window, per sd),
which is beta_j for R-INLA and beta_j * mean_k(-(r_k + c)^2 / r_k) for DFD-CP (r_k: posterior median relative rate;
the average over bins is treated as fixed, so the interval is that of beta_j, rescaled).  See exp4a.py.

Protocol (as experiments/E2/exp2a.py and E3/exp3.py, whose scores, splits and seeds are reused, so that the NLPDs
can be set against those of the same methods without covariates): a full fit (maps, coefficients, time) and n_cv
binomial thinning splits (q_out = 0.8; held-out log score per bin, predictive coverage, time).
"""
import os
import sys
import time
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ["../..", "../E2", "../E3"]:
    sys.path.append(os.path.join(HERE, p))

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from data import quadrature
from inference import DFDCP, RINLA
from exp2a import score, q_out, keys
from exp3 import arrays, Heartbeat

OUT = os.path.join(HERE, "output")
T0 = time.time()


def log(msg):
    m, s = divmod(int(time.time() - T0), 60)
    print(f"[{time.strftime('%H:%M:%S')} | {m:3d}:{s:02d} elapsed] {msg}", flush=True)


# ---------------------------------------------------------------- covariates per bin
def grid_interpolator(df, value):
    """Bilinear interpolator of a covariate given on a regular grid: df with columns x, y, value (original units)."""
    xs, ys = np.sort(df["x"].unique()), np.sort(df["y"].unique())
    V = df.pivot(index="x", columns="y", values=value).loc[xs, ys].to_numpy()
    return RegularGridInterpolator((xs, ys), V, bounds_error=False, fill_value=None)


def bin_average(bins, origin, scale, fns, m=4):
    """Average of each covariate over each bin (m x m points per bin), as a (K, n_cov) array.
    origin, scale: map from the original coordinates to the binned ones (x_binned = (x - origin) / scale)."""
    x, _, k = quadrature(bins, m)
    xo = np.asarray(origin) + x * scale
    cnt = np.bincount(k, minlength=bins.K)
    return np.stack([np.bincount(k, weights=f(xo), minlength=bins.K) / cnt for f in fns], axis=1)


def slope(df, value="elev"):
    """|grad elevation| (m per m) on the same regular grid, by central differences (one-sided at the edges)."""
    xs, ys = np.sort(df["x"].unique()), np.sort(df["y"].unique())
    E = df.pivot(index="x", columns="y", values=value).loc[xs, ys].to_numpy()
    gx, gy = np.gradient(E, xs, ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return pd.DataFrame(dict(x=X.ravel(), y=Y.ravel(), slope=np.hypot(gx, gy).ravel()))


# ---------------------------------------------------------------- fits
def fit(method, bins, basis, y, seed, X, names, budget, dfd_kw):
    """Fit one method with covariates X; returns the fit and a row with times, hyperparameters and, per covariate,
    the coefficient (mean, 95% interval; DFD-CP: scale of z, R-INLA: log scale) and the APE (median, 95% interval)."""
    obs = np.asarray(bins.area) > 0
    if method == "DFD-CP":
        f = DFDCP(basis, bins, seed=seed, X=X, offset="global").fit(y, **dfd_kw)   # covariates: global offset (v3.8 decision, 8 Nov)
        lo, mid, hi = f.coef_interval(0.95)
        r = np.asarray(f.rate_interval(0.95)[1])
        g = np.mean(f.dlogr_dlatent(r)[obs])                                       # mean d log r / d z (< 0)
        ape = (g * hi, g * mid, g * lo)
        row = dict(time_compute=f.t_fit, time_total=f.t_fit, range=f.range, sigma=f.sigma, c=f.c_typical, version=f.version,
                   dlogr_dz=g)
    else:
        f = RINLA(bins, n_nodes=basis.shape, int_strategy="eb", timeout=budget, X=X).fit(y)
        fx = f.fixed.loc[[f"cov{j + 1}" for j in range(len(names))]]
        lo, mid, hi = (fx[c].to_numpy() for c in ("0.025quant", "mean", "0.975quant"))
        ape = (lo, mid, hi)
        row = dict(time_compute=f.t_run, time_total=f.t_total, range=f.hyper.loc["Range for s", "mean"],
                   sigma=f.hyper.loc["Stdev for s", "mean"])
    for j, nm in enumerate(names):
        row.update({f"coef_{nm}": mid[j], f"coef_lo_{nm}": lo[j], f"coef_hi_{nm}": hi[j],
                    f"ape_{nm}": ape[1][j], f"ape_lo_{nm}": ape[0][j], f"ape_hi_{nm}": ape[2][j],
                    f"x_sd_{nm}": f.x_sd[j]})
    return f, row


def attempt(row, *args):
    try:
        f, info = fit(*args)
        row.update(status="ok", **info)
        return f, row
    except subprocess.TimeoutExpired:
        row.update(status="timeout")
    except Exception as err:                                                       # record and keep going
        row.update(status="error", error=repr(err))
    return None, row


# ---------------------------------------------------------------- protocol
METRICS = ["log_score", "pred_coverage", "time_compute"]


def save(tag, full, cv):
    pd.DataFrame(full).to_csv(os.path.join(OUT, f"{tag}_full.csv"), index=False)
    runs = pd.DataFrame(cv)
    runs.to_csv(os.path.join(OUT, f"{tag}_cv_runs.csv"), index=False)
    if "status" in runs and (runs["status"] == "ok").any():
        ok = runs[runs["status"] == "ok"]
        g = ok.groupby(["dataset", "n1", "n2", "method"], sort=False)[[c for c in METRICS if c in ok]]
        s = g.mean().join(g.std() / np.sqrt(g.count()), rsuffix="_se").join(g.size().rename("n_splits")).reset_index()
        s.to_csv(os.path.join(OUT, f"{tag}_cv_summary.csv"), index=False)


def run(tag, dataset, y, bins, basis, X, names, methods, splits, budget, dfd_kw, keep=None):
    """Full fit and thinning splits for each method; writes <tag>_full.csv, _cv_runs.csv, _cv_summary.csv,
    _maps.npz and _split_maps.npz in experiments/E4/output/.  keep: methods whose earlier rows are kept (not rerun)."""
    os.makedirs(OUT, exist_ok=True)
    full, cv = [], []
    if keep:
        for lst, f in [(full, "full"), (cv, "cv_runs")]:
            path = os.path.join(OUT, f"{tag}_{f}.csv")
            if os.path.exists(path) and os.path.getsize(path) > 1:     # an --n_cv 0 run leaves an empty cv file
                old = pd.read_csv(path)
                lst += old[old["method"].isin(keep)].to_dict("records")
    obs = np.asarray(bins.area) > 0
    info = dict(dataset=dataset, n1=bins.n1, n2=bins.n2, K_inside=int(obs.sum()), events=int(y.sum()),
                covariates=" ".join(names))
    log(f"{dataset} {bins.n1}x{bins.n2}: {info['events']} events, covariates {names}, budget {budget}")
    paths = [os.path.join(OUT, f"{tag}_{s}.npz") for s in ("maps", "split_maps")]
    maps, split_maps = (dict(np.load(p)) if keep and os.path.exists(p) else {} for p in paths)
    maps.update(n1=bins.n1, n2=bins.n2, extent=np.array(bins.extent), y=y, X=X, frac=np.asarray(bins.area) / bins.cell_area)

    active = []
    for method in methods:
        log(f"  full fit: {method}")
        with Heartbeat(method):
            f, row = attempt({**info, "method": method}, method, bins, basis, y, 0, X, names, budget, dfd_kw)
        full.append(row)
        if f is not None:
            maps.update(arrays(f, method, keys[method]))
            if budget is None or row["time_total"] <= budget:
                active.append(method)
            log(f"    {row['status']}  time {row['time_compute']:.2f}s  APE "
                + "  ".join(f"{nm} {row[f'ape_{nm}']:+.3f} [{row[f'ape_lo_{nm}']:+.3f}, {row[f'ape_hi_{nm}']:+.3f}]"
                            for nm in names))
        else:
            log(f"    {row['status']} {row.get('error', '')}")
        save(tag, full, cv)
        np.savez(paths[0], **maps)

    scale = (1 - q_out) / q_out
    for split in splits:
        rng = np.random.default_rng(10_000 + split)                               # the splits of E2 and E3
        y_fit = rng.binomial(y.astype(int), q_out).astype(float)
        y_eval = y - y_fit
        for method in methods:
            row = {**info, "split": split, "method": method}
            if method not in active:
                cv.append({**row, "status": "skipped"})
                continue
            with Heartbeat(method):
                f, row = attempt(row, method, bins, basis, y_fit, split, X, names, budget, dfd_kw)
            if f is not None:
                row.update(score(f, y_eval, scale, obs, split))
                split_maps.update(arrays(f, method, f"{keys[method]}_s{split}", full=False))
                np.savez(paths[1], **{k: v for k, v in split_maps.items()})
                msg = f"time {row['time_compute']:7.2f}s  log score {row['log_score']:.4f}"
            else:
                msg = row["status"]
            cv.append(row)
            log(f"  split {split:2d}  {method:12s} {msg}")
            save(tag, full, cv)
    save(tag, full, cv)
    return full, cv
