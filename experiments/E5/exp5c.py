"""Experiment 5c: DFD-CP and R-INLA on Washington DC robberies (2023) (experiments/E5/prepare.py), scored on held-out counts.
Same protocol, scores and helpers as experiments/E2/exp2a.py (10 thinning splits, held-out NLPD per bin, time);
three grids of 32, 64 and 128 bins along the longer side.

Outputs, in experiments/E5/output/:  exp5c_full.csv, exp5c_cv_runs.csv, exp5c_cv_summary.csv, maps_dc_robbery_<n1>.npz.
Run:  python experiments/E5/exp5c.py                (after prepare.py)
      python experiments/E5/exp5c.py --only DFD-CP  reruns DFD-CP only, keeping the other methods' results.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../E2"))

import exp2a

exp2a.DATA, exp2a.OUT = os.path.join(HERE, "data"), os.path.join(HERE, "output")

if __name__ == "__main__":
    exp2a.run("exp5c", "dc_robbery", [32, 64, 128])
