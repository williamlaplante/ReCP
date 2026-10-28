"""Experiment 2, summary for the paper (Section 5.2 and the appendix): held-out NLPD and compute time on bei, lansing
and gorillas.

Reads the thinning cross-validation runs of exp2a.py (bei), exp2b.py (lansing) and exp2c.py (gorillas), and adds a flat-intensity baseline:
on each split, the held-out counts are scored under y_eval_k ~ Pois(s e_k), with e_k the flat-intensity expected count
of the fitted counts and s = (1 - q_out) / q_out, i.e. the homogeneous Poisson process (no field).
For each dataset and resolution it reports, averaged over the 10 splits (standard errors over splits):
    NLPD per bin inside the window, for the flat baseline, DFD-CP and R-INLA (plug-in, "eb");
    gain = (NLPD_flat - NLPD_DFD-CP) / (NLPD_flat - NLPD_R-INLA): the fraction of R-INLA's improvement over a flat
           intensity that DFD-CP attains;
    compute time per fit, for DFD-CP and R-INLA (eb), and the largest NLPD difference between R-INLA "eb" and "auto".

Output: experiments/E2/output/exp2_table.csv  (and the table printed).
Run from the repository root, after exp2a.py, exp2b.py and exp2c.py:   python experiments/E2/exp2_summary.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../..")]

import numpy as np
import pandas as pd

from data import exposure
from inference.predictive import poisson_logpmf
from exp2a import load, n_cv, q_out, OUT

DATASETS = [("exp2a", "bei"), ("exp2b", "lansing"), ("exp2c", "gorillas")]


def flat_nlpd(name, n1):
    """NLPD per bin of the flat baseline on each thinning split (same splits as exp2a.run)."""
    y, bins, _ = load(name, n1)
    obs = bins.frac > 0
    out = []
    for split in range(n_cv):
        rng = np.random.default_rng(10_000 + split)
        y_fit = rng.binomial(y.astype(int), q_out).astype(float)
        mu = (1 - q_out) / q_out * np.asarray(exposure(y_fit, bins))
        out.append(-poisson_logpmf(y - y_fit, mu)[obs].mean())
    return np.array(out)


rows = []
for tag, name in DATASETS:
    runs = pd.read_csv(os.path.join(OUT, f"{tag}_cv_runs.csv"))
    runs = runs[runs["status"] == "ok"].assign(nlpd=lambda d: -d["log_score"])
    for n1, d in runs.groupby("n1"):
        nl = d.pivot(index="split", columns="method", values="nlpd")
        tm = d.pivot(index="split", columns="method", values="time_compute")
        flat = flat_nlpd(name, n1)
        se = lambda v: np.std(v, ddof=1) / np.sqrt(len(v))
        gain = (flat - nl["DFD-CP"].to_numpy()) / (flat - nl["R-INLA (eb)"].to_numpy())
        rows.append(dict(
            dataset=name, n1=n1, n2=int(d["n2"].iloc[0]), K=int(d["K_inside"].iloc[0]), events=int(d["events"].iloc[0]),
            nlpd_flat=flat.mean(), nlpd_flat_se=se(flat),
            nlpd_dfd=nl["DFD-CP"].mean(), nlpd_dfd_se=se(nl["DFD-CP"]),
            nlpd_inla=nl["R-INLA (eb)"].mean(), nlpd_inla_se=se(nl["R-INLA (eb)"]),
            gain=(flat.mean() - nl["DFD-CP"].mean()) / (flat.mean() - nl["R-INLA (eb)"].mean()),
            gain_min=gain.min(), gain_max=gain.max(),
            inla_better_splits=int((nl["R-INLA (eb)"] < nl["DFD-CP"]).sum()),
            time_dfd=tm["DFD-CP"].mean(), time_inla=tm["R-INLA (eb)"].mean(), time_inla_auto=tm["R-INLA (auto)"].mean(),
            speedup=tm["R-INLA (eb)"].mean() / tm["DFD-CP"].mean(),
            max_diff_eb_auto=(nl["R-INLA (eb)"] - nl["R-INLA (auto)"]).abs().max(),
        ))

table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT, "exp2_table.csv"), index=False)
pd.set_option("display.width", 250)
print(table.round(4).to_string(index=False))
