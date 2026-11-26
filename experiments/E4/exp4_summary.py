"""Experiment 4, summary of the real data with covariates (exp4b.py: bei; exp4c.py: the two BCI species).

Two tables, from the outputs of exp4b / exp4c and, read only, those of the same methods WITHOUT covariates on the same
data, grids and thinning splits (experiments/E2/output/exp2a_cv_runs.csv for bei, E3/output/exp3_<species>_<grid>_cv_runs.csv
for the species) and the flat baseline of E2 / E3 (exp2_table.csv, exp3_table.csv):
    exp4_nlpd.csv     held-out NLPD per bin (mean and standard error over the splits both runs have), Flat, each method
                      without and with covariates, and their mean time per fit
    exp4_effects.csv  full fits: each covariate's average partial effect on the log intensity (per sd), with 95%
                      interval, for both methods (R-INLA: beta; DFD-CP: beta * mean d log r / d z), and the coefficients
                      on each method's own scale
Run from the repo root, after exp4b.py / exp4c.py:   python experiments/E4/exp4_summary.py
"""
import os
import glob

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
E2, E3 = os.path.join(HERE, "../E2/output"), os.path.join(HERE, "../E3/output")
METHODS = ["DFD-CP", "R-INLA (eb)"]
se = lambda v: np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan


def read(path):
    """CSV as a DataFrame; empty (no splits, e.g. --n_cv 0) or missing files give an empty DataFrame."""
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


def without_covariates(dataset, n1, n2):
    """cv runs of the same methods without covariates (read only), or None."""
    if dataset == "bei":
        p = os.path.join(E2, "exp2a_cv_runs.csv")
        if not os.path.exists(p):
            return None
        d = pd.read_csv(p)
        return d[(d["dataset"] == "bei") & (d["n1"] == n1)]
    p = os.path.join(E3, f"exp3_{dataset}_{n1}x{n2}_cv_runs.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def flat(dataset, n1, n2):
    if dataset == "bei":
        t = pd.read_csv(os.path.join(E2, "exp2_table.csv"))
        r = t[(t["dataset"] == "bei") & (t["n1"] == n1)]
    else:
        t = pd.read_csv(os.path.join(E3, "exp3_table.csv"))
        r = t[(t["pattern"] == dataset) & (t["n1"] == n1)]
    return (float(r["nlpd_flat"].iloc[0]), float(r["nlpd_flat_se"].iloc[0])) if len(r) else (np.nan, np.nan)


nlpd_rows, eff_rows = [], []
for path in sorted(glob.glob(os.path.join(OUT, "exp4[bc]_*_cv_runs.csv"))):
    tag = os.path.basename(path)[: -len("_cv_runs.csv")]
    cv = read(path)
    if cv.empty:                                                              # full fits only: see below
        continue
    full = pd.read_csv(os.path.join(OUT, f"{tag}_full.csv"))
    dataset, n1, n2 = full["dataset"].iloc[0], int(full["n1"].iloc[0]), int(full["n2"].iloc[0])
    names = full["covariates"].iloc[0].split()

    # held-out NLPD, with and without covariates, on the splits both have
    row = dict(dataset=dataset, n1=n1, n2=n2)
    row["nlpd_flat"], row["nlpd_flat_se"] = flat(dataset, n1, n2)
    base = without_covariates(dataset, n1, n2)
    if "status" in cv:
        cv = cv[cv["status"] == "ok"]
    for m in METHODS:
        k = "dfd" if m == "DFD-CP" else "inla"
        w = cv[cv["method"] == m].set_index("split") if len(cv) else pd.DataFrame()
        b = base[(base["method"] == m) & (base["status"] == "ok")].set_index("split") if base is not None else pd.DataFrame()
        common = w.index.intersection(b.index) if len(w) and len(b) else w.index if len(w) else []
        if len(w):
            row.update({f"nlpd_{k}_cov": -w.loc[common, "log_score"].mean(), f"nlpd_{k}_cov_se": se(-w.loc[common, "log_score"]),
                        f"time_{k}_cov": w["time_compute"].mean(), f"n_splits_{k}": len(common)})
        if len(b) and len(common):
            nb = -b.loc[common, "log_score"]
            row.update({f"nlpd_{k}": nb.mean(), f"nlpd_{k}_se": se(nb), f"time_{k}": b.loc[common, "time_compute"].mean()})
            if len(w):                                                            # paired: gain from the covariates
                d = (-w.loc[common, "log_score"]) - nb
                row.update({f"cov_gain_{k}": -d.mean(), f"cov_gain_{k}_se": se(d)})
    nlpd_rows.append(row)

    # effects, from the full fits
    for _, r in full[full["status"] == "ok"].iterrows():
        for nm in names:
            eff_rows.append(dict(dataset=dataset, n1=n1, n2=n2, method=r["method"], covariate=nm,
                                 ape=r[f"ape_{nm}"], ape_lo=r[f"ape_lo_{nm}"], ape_hi=r[f"ape_hi_{nm}"],
                                 coef=r[f"coef_{nm}"], coef_lo=r[f"coef_lo_{nm}"], coef_hi=r[f"coef_hi_{nm}"],
                                 x_sd=r[f"x_sd_{nm}"], time_full=r["time_compute"], range=r["range"], sigma=r["sigma"]))

# full fits without split runs (e.g. 1 m grids, --n_cv 0): effects only
for path in sorted(glob.glob(os.path.join(OUT, "exp4[bc]_*_full.csv"))):
    tag = os.path.basename(path)[: -len("_full.csv")]
    if not read(os.path.join(OUT, f"{tag}_cv_runs.csv")).empty:
        continue
    full = pd.read_csv(path)
    names = full["covariates"].iloc[0].split()
    for _, r in full[full["status"] == "ok"].iterrows():
        for nm in names:
            eff_rows.append(dict(dataset=r["dataset"], n1=r["n1"], n2=r["n2"], method=r["method"], covariate=nm,
                                 ape=r[f"ape_{nm}"], ape_lo=r[f"ape_lo_{nm}"], ape_hi=r[f"ape_hi_{nm}"],
                                 coef=r[f"coef_{nm}"], coef_lo=r[f"coef_lo_{nm}"], coef_hi=r[f"coef_hi_{nm}"],
                                 x_sd=r[f"x_sd_{nm}"], time_full=r["time_compute"], range=r["range"], sigma=r["sigma"]))

nlpd, eff = pd.DataFrame(nlpd_rows), pd.DataFrame(eff_rows)
nlpd.to_csv(os.path.join(OUT, "exp4_nlpd.csv"), index=False)
eff.to_csv(os.path.join(OUT, "exp4_effects.csv"), index=False)
pd.set_option("display.width", 250)
print("Held-out NLPD per bin (lower is better); cov_gain = NLPD without - with covariates (paired over splits):")
print(nlpd.round(4).to_string(index=False))
print("\nAverage partial effects on log intensity per sd (full fits), 95% intervals:")
print(eff[["dataset", "n1", "n2", "covariate", "method", "ape", "ape_lo", "ape_hi", "time_full"]].round(4).to_string(index=False))
