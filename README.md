# Scalable Inference for Cox Processes via Generalised Bayes

Code for the reciprocal Cox process (ReCP).

## Structure

```
inference/       methods
  recp.py           ReCP: conjugate generalised Bayes posterior, hyperparameter tuning, marginals
  rinla/           R-INLA baseline (LGCP), run through Rscript
  mcmc.py          exact LGCP posterior by HMC
  mcmc_recp.py     exact ReCP posterior (Poisson likelihood) by HMC
  vi.py            VI baseline: Gaussian variational inference for the LGCP, same SPDE prior
  predictive.py    predictive distribution of held-out counts
basis.py         SPDE (Matérn) basis and prior precision
data.py          bins, windows, the bin-averaging matrix and exposures
models.py        latent fields and count models used to simulate data
experiments/     one folder per experiment; each script writes to its output/ folder
  E1/            simulations: exp1a (Table 1), exp1f / exp1g / exp1h (MCMC, VI, exact ReCP),
                 exp1b / exp1b_nolimit / exp1b_extra (Figure 3, scaling); exp1j (sensitivity to q)
  E2/            bei, lansing, gorillas (exp2a-c; exp2_summary.py for the table)
  E3/            Barro Colorado Island (exp3.py; exp3_summary.py)
  E4/            covariates (exp4a simulations, exp4b bei, exp4c BCI species; exp4_summary.py)
  E5/            Porto taxis and Washington DC crimes (prepare.py, then exp5a-d)
figures/         make_figures.py: all figures of the paper
```

## Setup

Python with `numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-sparse` (CHOLMOD, required), `threadpoolctl`,
and `selinv` for VI. R with `INLA`, `spatstat.data` and `spatstat.geom` for the INLA baseline and the
data exports. Figures are typeset with LaTeX (`pdflatex`).

## Data

- E2, E4: exported from `spatstat.data` by `get_data.R` (already in `data/`).
- E3: the BCI census (Condit et al. 2019, doi:10.15146/5xcp-0d46), downloaded by hand into `experiments/E3/data/`,
  then `Rscript experiments/E3/get_data.R`.
- E5: Porto taxi trips (ECML/PKDD 2015) and DC crime incidents (opendata.dc.gov), downloaded by hand into
  `experiments/E5/data/`, then `python experiments/E5/prepare.py`.

## Running

From the repository root, e.g. `python experiments/E1/exp1a.py`, then `python figures/make_figures.py`.

The paper is written in terms of the intensity λ. The inference code and the saved maps use the relative rate
r = λ / (average intensity of the data), an equivalent rescaling; the figures convert back to λ.
Each script's docstring lists its options. Times in the paper are on one thread of an Apple M1 laptop.
