"""Experiment 2b: DFD-CP and R-INLA on the clmfires point pattern (no truth), scored on held-out counts.

clmfires: forest fires in Castilla-La Mancha, Spain, irregular region (spatstat.data, exported by get_data.R).
Same protocol, scores and helpers as exp2a.py (bei); three resolutions, 48 / 96 / 192 bins along the longer side.

Outputs, in experiments/E2/output/:  exp2b_full.csv, exp2b_cv_runs.csv, exp2b_cv_summary.csv, maps_clmfires_<n1>.npz.
Look at them with view_run.ipynb.

Run:  python experiments/E2/exp2b.py              (after get_data.R)
      python experiments/E2/exp2b.py --only DFD-CP    reruns DFD-CP only, keeping the other methods' results.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from exp2a import run

if __name__ == "__main__":
    run("exp2b", "clmfires", [48, 96, 192])
