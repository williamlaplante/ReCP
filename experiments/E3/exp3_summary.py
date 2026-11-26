"""Experiment 3, summary for the paper (Section 5.3): held-out NLPD and compute time on the BCI plot, for each
species fitted (PATTERNS).

Reads the thinning cross-validation runs of exp3.py and adds the flat-intensity baseline of exp2_summary.py: on each
split, the held-out counts are scored under y_eval_k ~ Pois(s e_k), with e_k the flat-intensity expected count of the
fitted counts and s = (1 - q_out) / q_out.  For each grid it reports:
    NLPD per bin (mean and standard error over the splits each method has), for the flat baseline, DFD-CP and R-INLA (eb);
    on the splits fitted by both methods ("common"): the gain (NLPD_flat - NLPD_DFD-CP) / (NLPD_flat - NLPD_R-INLA),
    the number of splits where R-INLA has the lower NLPD, the mean NLPD difference DFD-CP - R-INLA and its paired
    standard error, and the mean compute times and their ratio;
    the full-data fits (exp3_<pattern>_<grid>_full.csv): each method's compute time and range (metres), and their ratio.
On the 1000 x 500 grid, R-INLA was fitted on split 1 only (exp3.py --inla_timing), so the common splits are that one.

Output: experiments/E3/output/exp3_table.csv  (and the table printed).
Run from the repository root, after exp3.py:   python experiments/E3/exp3_summary.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../..")]

import numpy as np
import pandas as pd

from data import exposure
from inference.predictive import poisson_logpmf
from exp3 import load, q_out, OUT

GRIDS = [(500, 250), (1000, 500)]
PATTERNS = ["hybapr", "faraoc"]                 # Pombalia prunifolia; Faramea occidentalis


def flat_nlpd(n1, n2, splits, pattern="all"):
    """NLPD per bin of the flat baseline on the given thinning splits (same splits as exp3.py)."""
    y, bins, _ = load(n1, n2, pattern)
    out = []
    for split in splits:
        rng = np.random.default_rng(10_000 + split)
        y_fit = rng.binomial(y.astype(int), q_out).astype(float)
        mu = (1 - q_out) / q_out * np.asarray(exposure(y_fit, bins))
        out.append(-poisson_logpmf(y - y_fit, mu).mean())
    return pd.Series(out, index=splits)


se = lambda v: np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
rows = []
for pattern in PATTERNS:
  for n1, n2 in GRIDS:
    row = dict(pattern=pattern, n1=n1, n2=n2, K=n1 * n2, bin_m=1000 / n1)
    path = os.path.join(OUT, f"exp3_{pattern}_{n1}x{n2}_full.csv")
    if os.path.exists(path):
        full = pd.read_csv(path).set_index("method")
        full = full[full["status"] == "ok"]
        for m, k in [("DFD-CP", "dfd"), ("R-INLA (eb)", "inla")]:
            if m in full.index:
                row.update({f"full_time_{k}": full.loc[m, "time_compute"], f"full_range_m_{k}": 1000 * full.loc[m, "range"]})
        if {"DFD-CP", "R-INLA (eb)"} <= set(full.index):
            row["full_speedup"] = full.loc["R-INLA (eb)", "time_compute"] / full.loc["DFD-CP", "time_compute"]
    path = os.path.join(OUT, f"exp3_{pattern}_{n1}x{n2}_cv_runs.csv")
    runs = pd.read_csv(path) if os.path.exists(path) and os.path.getsize(path) > 1 else pd.DataFrame()   # empty for --n_cv 0
    if "status" not in runs or not (runs["status"] == "ok").any():
        if len(row) > 5:
            rows.append(row)
        continue
    runs = runs[runs["status"] == "ok"].assign(nlpd=lambda d: -d["log_score"])
    nl = runs.pivot(index="split", columns="method", values="nlpd")
    tm = runs.pivot(index="split", columns="method", values="time_compute")
    flat = flat_nlpd(n1, n2, list(nl.index), pattern)
    dfd, inla = nl["DFD-CP"].dropna(), nl.get("R-INLA (eb)", pd.Series(dtype=float)).dropna()
    common = dfd.index.intersection(inla.index)
    f, d, i = flat[common], dfd[common], inla[common]
    rows.append(dict(**row, events=int(runs["events"].iloc[0]),
        nlpd_flat=flat.mean(), nlpd_flat_se=se(flat), n_flat=len(flat),
        nlpd_dfd=dfd.mean(), nlpd_dfd_se=se(dfd), n_dfd=len(dfd), time_dfd=tm["DFD-CP"].dropna().mean(),
        nlpd_inla=inla.mean(), nlpd_inla_se=se(inla), n_inla=len(inla),
        time_inla=tm["R-INLA (eb)"].dropna().mean() if len(inla) else np.nan,
        n_common=len(common),
        common_nlpd_flat=f.mean(), common_nlpd_dfd=d.mean(), common_nlpd_inla=i.mean(),
        gain=(f.mean() - d.mean()) / (f.mean() - i.mean()) if len(common) else np.nan,
        inla_better_splits=int((i < d).sum()),
        diff_dfd_inla=(d - i).mean(), diff_dfd_inla_se=se(d - i),
        common_time_dfd=tm.loc[common, "DFD-CP"].mean(),
        common_time_inla=tm.loc[common, "R-INLA (eb)"].mean() if len(common) else np.nan,
        speedup=tm.loc[common, "R-INLA (eb)"].mean() / tm.loc[common, "DFD-CP"].mean() if len(common) else np.nan,
    ))

table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT, "exp3_table.csv"), index=False)
pd.set_option("display.width", 250)
print(table.round(4).T.to_string())
