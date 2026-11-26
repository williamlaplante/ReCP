"""Experiment 5d: DFD-CP and R-INLA on all the Porto taxi pick-ups in the box (porto_all, about 500,000 trips;
experiments/E5/prepare.py), scored on held-out counts: the high-count regime, where DFD-CP won on 20,000 trips at the
coarsest grid (exp5a).  Same protocol as experiments/E2/exp2a.py; grids of 64, 128 and 256 bins along the longer side.

Outputs, in experiments/E5/output/:  exp5d_full.csv, exp5d_cv_runs.csv, exp5d_cv_summary.csv, maps_porto_all_<n1>.npz.
Run:  python experiments/E5/exp5d.py                (after prepare.py)
      python experiments/E5/exp5d.py --only DFD-CP  reruns DFD-CP only, keeping the other methods' results.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../E2"))

import exp2a

exp2a.DATA, exp2a.OUT = os.path.join(HERE, "data"), os.path.join(HERE, "output")

if __name__ == "__main__":
    exp2a.run("exp5d", "porto_all", [64, 128, 256])
