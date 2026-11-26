"""Experiment 5b: DFD-CP and R-INLA on Washington DC thefts (THEFT/OTHER, 2023) (experiments/E5/prepare.py), scored on held-out counts.
Same protocol, scores and helpers as experiments/E2/exp2a.py (10 thinning splits, held-out NLPD per bin, time);
three grids of 32, 64 and 128 bins along the longer side.

Outputs, in experiments/E5/output/:  exp5b_full.csv, exp5b_cv_runs.csv, exp5b_cv_summary.csv, maps_dc_theft_<n1>.npz.
Run:  python experiments/E5/exp5b.py                (after prepare.py)
      python experiments/E5/exp5b.py --only DFD-CP  reruns DFD-CP only, keeping the other methods' results.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../E2"))

import exp2a

exp2a.DATA, exp2a.OUT = os.path.join(HERE, "data"), os.path.join(HERE, "output")

if __name__ == "__main__":
    exp2a.run("exp5b", "dc_theft", [32, 64, 128])
