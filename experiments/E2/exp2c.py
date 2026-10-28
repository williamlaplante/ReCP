"""Experiment 2c: DFD-CP and R-INLA on the gorillas point pattern (no truth), scored on held-out counts.

gorillas: 647 gorilla nest sites in the Kagwene Gorilla Sanctuary, Cameroon, an irregular region (spatstat.data,
exported by get_data.R; group, season and date marks dropped).
Same protocol, scores and helpers as exp2a.py (bei); three grids of 32, 64 and 128 bins along the longer side.

Outputs, in experiments/E2/output/:  exp2c_full.csv, exp2c_cv_runs.csv, exp2c_cv_summary.csv, maps_gorillas_<n1>.npz.

Run:  python experiments/E2/exp2c.py              (after get_data.R)
      python experiments/E2/exp2c.py --only DFD-CP    reruns DFD-CP only, keeping the other methods' results.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from exp2a import run

if __name__ == "__main__":
    run("exp2c", "gorillas", [32, 64, 128])
