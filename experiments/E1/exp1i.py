"""Experiment 1i: ReCP's per-bin marginals against exact sampling of the truncated posterior (paper, Appendix A.3).

Posterior of the fitted ReCP:  theta ~ N(m, P^{-1}) restricted to T = {theta : 0 < (A theta)_k <= 1 for every bin k},
so  u = A theta ~ N(A m, M),  M = A P^{-1} A^T,  restricted to 0 < u_k <= 1.  (u is the vector called z in recp.py;
bins outside the window of a point pattern carry no data and are not constrained.)
    approximate   each u_k ~ N(a_k^T m, v_k) truncated to (0, 1]  (what ReCP reports; v_k from 250 draws)
    exact         samples of the restricted Gaussian u, by exact Hamiltonian Monte Carlo (Pakman & Paninski, 2014):
                  trajectories  u(t) = A m + a cos t + b sin t  of length pi/2,  b ~ N(0, M) by perturb-and-solve,
                  reflected at the walls u_k = 0 and u_k = 1.  No discretisation error, every proposal is accepted.
Both use the same fit (hyperparameters and offsets), so only the marginalisation differs.  The difference between two
independent exact chains is reported next to every comparison (Monte Carlo noise).

Settings (--set):
    hole      64 x 64 bins; a central square holding a quarter of the bins, where the expected count is 1% of the
              average over all bins; elsewhere a draw of the true model (exp1a), rescaled so that the total is the same.
              0.35, 3.5 and 35 expected events per bin.  Reported inside the square, in its centre (the middle
              16 x 16 of its 32 x 32 bins, away from the jump in intensity), outside it, and overall.
    plain     64 x 64 bins, the simulations of exp1a at 0.035, 0.35 and 3.5 expected events per bin.
    gorillas  the gorillas point pattern on 64 bins along the longer side, fitted to one 80% thinning (split 0 of
              exp2c) and scored on the held-out 20%.

Per fit and region, on the intensity:  width_ratio  median over bins of (approximate width / exact width) of the 95%
interval;  width_ratio_total  summed approximate widths / summed exact widths (dominated by the high-intensity bins);
upper_ratio, median_ratio  median over bins of (approximate / exact) upper bound and posterior median;  median_gap
mean over bins of |approximate median / exact median - 1|;  coverage and MAE (in units of the average intensity) of both
against the truth (simulations);  held-out NLPD per bin of both (gorillas).
*_mc: the same quantity between the two exact chains.

Outputs, in experiments/E1/output/:  exp1i_<set>.csv  (one row per fit and region; rewritten after every fit),
    maps/exp1i_*.npz  (per-bin lower bound, median and upper bound of every method).

Run:  python experiments/E1/exp1i.py --check                 tests the sampler against rejection sampling
      python experiments/E1/exp1i.py --set hole
      python experiments/E1/exp1i.py --set plain
      python experiments/E1/exp1i.py --set gorillas
Needs numba.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../.."))
sys.path.append(os.path.join(HERE, "../E2"))
sys.path.append(HERE)

import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit
from threadpoolctl import threadpool_limits

from basis import hat_basis
from data import Bins
from inference import ReCP, predictive
from inference.mcmc import split_rhat, ess
import exp1a

OUT = exp1a.OUT
SEEDS = range(5)
N_CHAINS, N_SAMPLES, N_BURN = 2, 2000, 100
HOLE_LEVEL = 0.01                                      # expected count in the square, relative to the average


# ---------------------------------------------------------------- exact sampler (u space)
@njit(cache=True)
def _trajectory(a, b, M, lo, hi, length, max_bounce):
    """Exact HMC trajectory for  d ~ N(0, M)  restricted to  lo <= d <= hi:  d(t) = a cos t + b sin t.
    a (position) and b (velocity) are updated in place.  Returns the number of reflections, or -1 if above max_bounce."""
    K, two_pi = a.shape[0], 2 * np.pi
    left, n = length, 0
    while True:
        t_hit, k_hit = left, -1
        for k in range(K):
            r2 = a[k] * a[k] + b[k] * b[k]
            # d_k(t) = r cos(t - phi); each wall has one time per period at which d_k leaves the box through it
            if r2 > hi[k] * hi[k]:
                t = (np.arctan2(b[k], a[k]) - np.arccos(hi[k] / np.sqrt(r2))) % two_pi
                if t > two_pi - 1e-9:
                    t = 0.0
                if t < t_hit:
                    t_hit, k_hit = t, k
            if r2 > lo[k] * lo[k]:
                t = (np.arctan2(b[k], a[k]) + np.arccos(lo[k] / np.sqrt(r2))) % two_pi
                if t > two_pi - 1e-9:
                    t = 0.0
                if t < t_hit:
                    t_hit, k_hit = t, k
        c, s = np.cos(t_hit), np.sin(t_hit)
        for k in range(K):
            ak = a[k]
            a[k] = ak * c + b[k] * s
            b[k] = b[k] * c - ak * s
        if k_hit < 0:
            return n
        # reflect the velocity off wall k_hit in the metric M^{-1}:  b <- b - 2 b_k / M_kk  M[:, k]
        f = 2 * b[k_hit] / M[k_hit, k_hit]
        for k in range(K):
            b[k] -= f * M[k_hit, k]                    # M symmetric, row access
        left -= t_hit
        n += 1
        if n > max_bounce:
            return -1


def sample_box(mean, M, velocities, start, n_samples=N_SAMPLES, n_burn=N_BURN, max_bounce=10**6):
    """Samples of N(mean, M) restricted to (0, 1]^K.  velocities(n) -> (K, n) draws of N(0, M).  start: in the box.
    Returns the draws (n_samples, K), the mean number of reflections per trajectory and the number of trajectories
    abandoned (kept at their starting point)."""
    lo, hi = -mean, 1 - mean
    a = start - mean
    draws = np.empty((n_samples, len(mean)), dtype=np.float32)
    n_total, bounces, abandoned = n_burn + n_samples, 0, 0
    V = None
    for it in range(n_total):
        if it % 100 == 0:
            V = np.ascontiguousarray(velocities(min(100, n_total - it)).T)
        a0 = a.copy()
        n = _trajectory(a, V[it % 100].copy(), M, lo, hi, np.pi / 2, max_bounce)
        if n < 0 or np.any(a < lo - 1e-8) or np.any(a > hi + 1e-8):
            a, abandoned = a0, abandoned + 1
        else:
            bounces += n
        if it >= n_burn:
            draws[it - n_burn] = np.clip(mean + a, 1e-12, 1.0)
    return draws, bounces / n_total, abandoned


def posterior_of_u(f, obs):
    """Mean A m and covariance M = A P^{-1} A^T of u on the bins obs, from the fitted ReCP f, and a function drawing
    velocities from N(0, M) by perturb-and-solve (as ReCP.spread_draws)."""
    assert f.T == 1 and not f.n_cov and f.offset == "plugin"
    Q, _ = f.prior(f.psi)
    s = f.solve(f.y, f.e, Q)
    np.testing.assert_allclose(s.m, f.m)
    A = sp.csr_matrix(f.At)[obs]
    AT = A.T.tocsc()
    K = A.shape[0]
    M = np.empty((K, K))
    for i in range(0, K, 256):
        M[:, i:i + 256] = A @ s.solve(AT[:, i:i + 256].toarray())
    M = 0.5 * (M + M.T)
    R = sp.csr_matrix(np.sqrt(f.alpha) * (f.kappa**2 * f.C + f.G) @ f.C_isqrt)
    At_all = sp.csr_matrix(f.At)
    sqrt_tau = np.sqrt(s.tau)

    def velocities(rng):
        def draw(n):
            eps1 = rng.standard_normal((R.shape[1], n))
            eps2 = rng.standard_normal((At_all.shape[0], n))
            return A @ s.solve(R @ eps1 + At_all.T @ (sqrt_tau[:, None] * eps2))
        return draw

    return A @ s.m, M, velocities


def exact_chains(f, obs, seed=0, n_samples=N_SAMPLES):
    """N_CHAINS independent chains of the restricted Gaussian u for the fitted ReCP f: draws (chains, n_samples, K)."""
    mean, M, velocities = posterior_of_u(f, obs)
    chains, bounces, abandoned = [], [], 0
    for c in range(N_CHAINS):
        rng = np.random.default_rng([seed, c])
        start = np.clip(mean + velocities(rng)(1)[:, 0], 0.02, 0.98)            # a different start per chain
        d, b, ab = sample_box(mean, M, velocities(rng), start, n_samples=n_samples)
        chains.append(d)
        bounces.append(b)
        abandoned += ab
    return np.stack(chains), float(np.mean(bounces)), abandoned


# ---------------------------------------------------------------- comparison
def intensity_summaries(f, z_draws, obs):
    """(lo, median, hi) of the relative rate on the bins obs from draws of u (n, K_obs):  r = c (1 / u - 1) is
    decreasing in u, so its quantiles are those of u in reverse order."""
    q = np.quantile(z_draws, [0.975, 0.5, 0.025], axis=0)
    c = f.c[obs]
    return [np.maximum(c / q[i] - c, 1e-6) for i in range(3)]             # floor R_MIN, as in ReCP.link


def compare(f, obs, draws):
    """Per-bin (lo, median, hi) of the approximate marginals, of the pooled exact draws and of each exact chain."""
    approx = [np.asarray(v)[obs] for v in f.rate_interval(0.95)]
    exact = intensity_summaries(f, draws.reshape(-1, draws.shape[-1]), obs)
    chains = [intensity_summaries(f, d, obs) for d in draws]
    return dict(approx=approx, exact=exact, chain1=chains[0], chain2=chains[1])


def region_row(S, k, truth=None):
    """Comparison over the bins k (boolean mask) of the summaries S; truth: true relative rate (simulations)."""
    (la, ma, ha), (le, me, he) = [v[k] for v in S["approx"]], [v[k] for v in S["exact"]]
    (l1, m1, h1), (l2, m2, h2) = [v[k] for v in S["chain1"]], [v[k] for v in S["chain2"]]
    row = dict(n_bins_region=int(k.sum()),
               width_ratio=np.median((ha - la) / (he - le)), width_ratio_mc=np.median((h1 - l1) / (h2 - l2)),
               width_ratio_total=np.sum(ha - la) / np.sum(he - le),
               upper_ratio=np.median(ha / he), median_ratio=np.median(ma / me),
               median_gap=np.mean(np.abs(ma / me - 1)), median_gap_mc=np.mean(np.abs(m1 / m2 - 1)))
    if truth is not None:
        t = truth[k]
        row.update(coverage_approx=np.mean((t >= la) & (t <= ha)), coverage_exact=np.mean((t >= le) & (t <= he)),
                   mae_approx=np.mean(np.abs(ma - t)), mae_exact=np.mean(np.abs(me - t)))
    return row


def save_maps(name, S, **extra):
    d = os.path.join(OUT, "maps")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, name + ".npz"),
                        **{f"{m}_{s}": v for m, vs in S.items() for s, v in zip(("lo", "med", "hi"), vs)}, **extra)


def diagnostics(draws, bounces, abandoned, t_exact):
    return dict(rhat_max=float(np.max(split_rhat(draws))), ess_min=float(np.min(ess(draws))),
                bounces=bounces, abandoned=abandoned, time_exact=t_exact)


# ---------------------------------------------------------------- the three settings
def hole_mask(bins, side=0.5):
    """Central square with side `side` times that of the domain (0.5: a quarter of the bins)."""
    n = bins.n1
    i = slice(round(n * (1 - side) / 2), round(n * (1 + side) / 2))
    k = np.zeros((n, n), bool)
    k[i, i] = True
    return k.ravel()


def simulate_hole(truth, bins, seed, epb):
    """exp1a's simulation with the expected count inside the square set to HOLE_LEVEL x the average and the rest
    rescaled so that the total expected count is unchanged.  Returns the counts and the expected counts."""
    _, Lam, _ = exp1a.simulate(truth, bins, seed, epb)
    hole = hole_mask(bins)
    Lam = np.array(Lam, dtype=float)
    Lam[hole] = HOLE_LEVEL * epb
    Lam[~hole] *= (epb * bins.K - Lam[hole].sum()) / Lam[~hole].sum()
    y = np.random.default_rng([seed, 1]).poisson(Lam).astype(float)
    return y, Lam


def run_simulations(name, levels):
    bins, basis = Bins(64), hat_basis(65)
    obs = np.ones(bins.K, bool)
    rows = []
    for truth in exp1a.truths:
        for epb in levels:
            for seed in SEEDS:
                if name == "hole":
                    y, Lam = simulate_hole(truth, bins, seed, epb)
                    hole = hole_mask(bins)
                    regions = dict(all=obs, inside=hole, centre=hole_mask(bins, 0.25), outside=~hole)
                else:
                    y, Lam, _ = exp1a.simulate(truth, bins, seed, epb)
                    regions = dict(all=obs)
                f = ReCP(basis, bins, seed=seed).fit(y)
                rate_true = Lam / f.e                                              # lambda_k / lambda_bar
                t0 = time.time()
                draws, bounces, abandoned = exact_chains(f, obs, seed=seed)
                diag = diagnostics(draws, bounces, abandoned, time.time() - t0)
                S = compare(f, obs, draws)
                save_maps(f"exp1i_{name}_{truth}_{epb:g}_{seed}", S, rate_true=rate_true)
                for region, k in regions.items():
                    rows.append(dict(setting=name, truth=truth, events_per_bin=epb, seed=seed, region=region,
                                     **region_row(S, k, rate_true), **diag))
                pd.DataFrame(rows).to_csv(os.path.join(OUT, f"exp1i_{name}.csv"), index=False)
                for r in rows[-len(regions):]:
                    print(f"{name} {truth:7s} {epb:6g}/bin seed {seed} {r['region']:7s} "
                          f"width {r['width_ratio']:.3f} ({r['width_ratio_mc']:.3f})  gap {r['median_gap']:.3f} "
                          f"({r['median_gap_mc']:.3f})  cov {r['coverage_approx']:.3f}/{r['coverage_exact']:.3f}  "
                          f"mae {r['mae_approx']:.3f}/{r['mae_exact']:.3f}  bounces {r['bounces']:.0f} "
                          f"rhat {r['rhat_max']:.3f}  {r['time_exact']:.0f}s", flush=True)


def run_gorillas():
    from exp2a import load
    y, bins, basis = load("gorillas", 64)
    obs = bins.frac > 0
    y_fit = np.random.default_rng(10_000).binomial(y.astype(int), 0.8).astype(float)   # split 0 of exp2c
    y_eval, scale = y - y_fit, 0.25
    f = ReCP(basis, bins, seed=0).fit(y_fit, sigma0=(0.5, 2.0))
    t0 = time.time()
    draws, bounces, abandoned = exact_chains(f, obs, seed=0)
    diag = diagnostics(draws, bounces, abandoned, time.time() - t0)
    S = compare(f, obs, draws)
    save_maps("exp1i_gorillas", S, obs=obs, y_fit=y_fit, y_eval=y_eval)

    mu = scale * np.asarray(f.e)[obs]                                             # expected count per unit rate
    nlpd = lambda R: -np.mean(predictive.logpmf(y_eval[obs], mu[:, None] * R, np.full(R.shape[1], 1 / R.shape[1])))
    c = f.c[obs]
    rates = lambda d: np.maximum(c[:, None] / d.T - c[:, None], 1e-6)              # (K, n) from draws (n, K)
    R_approx = f.rate_nodes()[0][obs]
    nlpd_flat = -np.mean(predictive.logpmf(y_eval[obs], (scale * y_fit.sum() * bins.area[obs] / bins.area.sum())[:, None],
                                           np.ones(1)))
    row = dict(setting="gorillas", region="all", events_per_bin=y_fit.sum() / obs.sum(),
               empty_fraction=np.mean(y_fit[obs] == 0), **region_row(S, np.ones(obs.sum(), bool)),
               nlpd_approx=nlpd(R_approx), nlpd_exact=nlpd(rates(draws.reshape(-1, obs.sum()))),
               nlpd_chain1=nlpd(rates(draws[0])), nlpd_chain2=nlpd(rates(draws[1])), nlpd_flat=nlpd_flat, **diag)
    pd.DataFrame([row]).to_csv(os.path.join(OUT, "exp1i_gorillas.csv"), index=False)
    print(pd.Series(row).to_string())


# ---------------------------------------------------------------- test of the sampler
def check():
    """Sampler against rejection sampling, on fitted ReCP posteriors small enough for rejection to work."""
    for n, epb, n_draws in [(8, 1.0, 400_000), (6, 0.35, 40_000)]:
        bins, basis = Bins(n), hat_basis(n + 1)
        y, _, _ = exp1a.simulate("lgcp", bins, 3, epb)
        f = ReCP(basis, bins, seed=3).fit(y)
        mean, M, velocities = posterior_of_u(f, np.ones(bins.K, bool))
        # exact reference: draws of N(mean, M) kept if every component lies in (0, 1]
        L, rng = np.linalg.cholesky(M), np.random.default_rng(0)
        kept, n_kept, tried = [], 0, 0
        while n_kept < n_draws:
            u = mean + rng.standard_normal((200_000, len(mean))) @ L.T
            tried += len(u)
            kept.append(u[np.all((u > 0) & (u <= 1), axis=1)])
            n_kept += len(kept[-1])
            assert tried < 5e8, "acceptance too low"
        ref = np.concatenate(kept)
        hmc, bounces, abandoned = sample_box(mean, M, velocities(np.random.default_rng(1)),
                                             np.clip(mean, 0.02, 0.98), n_samples=n_draws)
        se = np.sqrt(ref.var(axis=0) * (1 / len(ref) + 1 / ess(hmc[None])))
        z = (hmc.mean(axis=0) - ref.mean(axis=0)) / se
        q = [0.025, 0.5, 0.975]
        dq = np.abs(np.quantile(hmc, q, axis=0) - np.quantile(ref, q, axis=0)) / ref.std(axis=0)
        print(f"{n} x {n} bins, {epb} events per bin:  Pr(all u in (0, 1]) = {len(ref) / tried:.2e};  "
              f"{len(ref)} reference draws, {len(hmc)} HMC draws, {bounces:.1f} reflections per trajectory, {abandoned} abandoned")
        print(f"  means:      (HMC - reference) / standard error over the bins: sd {z.std():.2f}, largest {np.abs(z).max():.2f}")
        print(f"  quantiles:  largest |HMC - reference| / sd  (2.5%, 50%, 97.5%): {np.round(dq.max(axis=1), 3)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["hole", "plain", "gorillas"])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    with threadpool_limits(limits=1):
        if args.check:
            check()
        if args.set == "hole":
            run_simulations("hole", [0.35, 3.5, 35.0])
        elif args.set == "plain":
            run_simulations("plain", [0.035, 0.35, 3.5])
        elif args.set == "gorillas":
            run_gorillas()
