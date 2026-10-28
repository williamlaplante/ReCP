"""Experiment 2b: DFD-CP and R-INLA on the lansing point pattern (no truth), scored on held-out counts.

lansing: 2,251 trees of all species in Lansing Woods, Michigan, a 924 x 924 ft square (spatstat.data, exported by
get_data.R; species marks dropped).
Same protocol, scores and helpers as exp2a.py (bei); three grids of 32 x 32, 64 x 64 and 128 x 128 bins.

Outputs, in experiments/E2/output/:  exp2b_full.csv, exp2b_cv_runs.csv, exp2b_cv_summary.csv, maps_lansing_<n1>.npz.
(The clmfires results that used to be exp2b are kept in output/archive_clmfires/.)

Run:  python experiments/E2/exp2b.py              (after get_data.R)
      python experiments/E2/exp2b.py --only DFD-CP    reruns DFD-CP only, keeping the other methods' results.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from exp2a import run

if __name__ == "__main__":
    run("exp2b", "lansing", [32, 64, 128])
