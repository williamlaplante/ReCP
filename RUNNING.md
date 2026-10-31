# Running experiments (for Claude: always give William these steps)

**Before anything:** run on William's Mac, in the conda env `DSM`, from the repo root.
```bash
conda activate DSM
cd ~/Projects/LGCPs
python -c "import sksparse.cholmod"          # must succeed; inference/dfd.py now refuses to run without CHOLMOD
                                              # (override with DFDCP_ALLOW_SUPERLU=1, e.g. in the cloud sandbox; never for reported times)
Rscript -e 'library(INLA)'                    # only if R-INLA is run
```
Optional, only for exact variances (`DFDCP(..., variances="exact")`, not the default: intermittent native crashes
were seen with it on 29 Oct 2026). `selinv` has no macOS wheel; build it from source in DSM:
```bash
conda install -c conda-forge gfortran meson ninja numba
pip install selinv --no-binary selinv
```
Wrap long runs in `caffeinate -i bash -c '...'`, log to `rerun_logs/`, keep the Mac plugged in and idle (times go in the paper).

**Method version:** DFD-CP v3.3 (31 Oct 2026: tuning objectives summed over bins (v3.2), L-BFGS-B stopped at a relative reduction of 1e-7 (v3.3); v3.1 of 29 Oct 2026): predictive tuning score (warm-started from the plug-in score), variances
from 250 perturb-and-solve draws. v2.4 is in `archive/dfd_v2_4.py`; `DFDCP(..., score="plug-in")` reproduces its tuning.

**Tuning starts:** simulations (E1) start sigma at 0.5 only; the point patterns (E2, `exp2a.py`) also start at 2.

**Scripts** (`--only DFD-CP` reruns DFD-CP and keeps the stored R-INLA rows):

| Script | Paper | Notes |
|---|---|---|
| `experiments/E1/exp1a.py` | Table 1 (accuracy, 64x64) | |
| `experiments/E1/exp1b.py` | Fig. 2 (scaling) + text | R-INLA part takes hours |
| `experiments/E1/exp1c.py` | identity link vs DFD-CP (Sec. 4.1.4, appendix) | `--only DFD-CP "DFD-CP (forward)"` |
| `experiments/E1/exp1d.py` | DFD-CP vs Bregman (appendix) | no R-INLA; always reruns all |
| `experiments/E1/fig1.py` | Fig. 1 data (`fig1_maps.npz`) | always reruns R-INLA too (~1 min) |
| `experiments/E2/exp2a.py`, `exp2b.py`, `exp2c.py` | Table 2, Fig. 3 (bei, lansing, gorillas) | data already in `E2/data` (`get_data.R` once) |
| `experiments/E2/exp2_summary.py` | prints Table 2 numbers | after exp2a-c |
| `paper/make_figures.py` | all figures | run from repo root |

Example: `python experiments/E1/exp1a.py --only DFD-CP 2>&1 | tee rerun_logs/exp1a.log`

**After:** `git add -A experiments && git commit -m "..."`. Do not write `paper/main.pdf` from a Claude session.
