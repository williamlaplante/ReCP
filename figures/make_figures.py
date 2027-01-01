"""Figures of the paper, written next to this script, in figures/.  Run from the repository root:  python figures/make_figures.py

The saved maps hold relative rates (intensity / average intensity of the data); the figures show intensities.

    teaser_bci.pdf   Figure 1: Pombalia prunifolia on 1 m bins, trees and ReCP / R-INLA posterior medians (E3 outputs)
    priors.pdf       Figure 2: priors on the intensity implied by the log, reciprocal and identity links (no data)
    scaling.pdf      Figure 3: time per fit against the number of bins (E1: exp1b, exp1b_nolimit, exp1b_extra)
    realdata.pdf     Figure 4: held-out NLPD of ReCP minus that of R-INLA on every real dataset (E2, E3, E5)
    spatstat.pdf     appendix: bei, gorillas, lansing, events and posterior medians (E2 maps)
    realdata_maps.pdf  appendix: Porto and DC, counts and posterior medians (E5 maps)
    bci_species.pdf  appendix: the two BCI species on 1 m bins (E3 maps)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # repository root
OUT = os.path.join(ROOT, "figures")
MAP_COLOURS = ["#f7fafe", "#cfe0f6", "#8db8eb", "#4a8fdf", "#2a78d6", "#1d5ca8"]   # light-to-mid blue ramp for maps
FOREST_COLOURS = ["#f7fbf4", "#d6edca", "#a5d58f", "#6bb75a", "#3f9640", "#2a7531"]  # light-to-mid green ramp (BCI)
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#d62728"
DARKRED = "#a51d2d"    # used with ORANGE, where RED is too close to it (OKLab distance 11.8)
BCI_HECTARES = 50.0    # Barro Colorado Island plot: 1000 m x 500 m
LIGHTBLUE = "#7aaee8"  # a second BLUE; low contrast on white (2.3:1), so always with its own line style
# Every figure is typeset by LaTeX (pgf backend with pdflatex), so its text matches the paper.
plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
                     "pgf.preamble": r"\usepackage{amsmath}", "savefig.format": "pdf"})
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
                     "axes.labelcolor": "#222", "xtick.color": "#555", "ytick.color": "#555", "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "pdf.fonttype": 42})


def figure_scaling(height=1.6, budget=1000.0):
    """Compute time against the number of bins, LGCP data, linear axes, one panel sized for half the page width (height
    set so that figure and caption match Table 1 beside it).  Each inference method on its own model: ReCP, R-INLA
    (plug-in hyperparameters), VI and MCMC (at R-INLA's hyperparameters) on the LGCP, with a budget of 1000 s per fit
    (17 Nov 2026); a method is shown up to the largest grid where all 5 fits finished.
    Sources: exp1b_summary.csv (ReCP, R-INLA up to 384 x 384, all under 600 s), exp1b_nolimit_runs.csv (R-INLA at
    512 x 512, all under 1000 s), exp1b_extra_runs.csv (VI, MCMC)."""
    out = os.path.join(ROOT, "experiments", "E1", "output")
    b = pd.read_csv(os.path.join(out, "exp1b_summary.csv"))
    b = b[(b.truth == "lgcp") & b.method.isin(["ReCP", "R-INLA (eb)"])][["truth", "n_bins", "method", "time_compute",
                                                                         "time_compute_se"]]
    parts = [b]
    for fname in ["exp1b_nolimit_runs.csv", "exp1b_extra_runs.csv"]:
        path = os.path.join(out, fname)
        if not os.path.exists(path):
            continue
        e = pd.read_csv(path)
        e = e[e.truth == "lgcp"]
        # a grid is shown if no fit there went over the budget; times averaged over the fits that finished
        ok = e.groupby(["n_bins", "method"]).status.apply(lambda s: not (s == "timeout").any() and (s == "ok").any())
        ok = ok[ok].index
        e = e[e.set_index(["n_bins", "method"]).index.isin(ok) & (e.status == "ok") & (e.time_compute <= budget)]
        g = e.groupby(["truth", "n_bins", "method"]).time_compute
        parts.append(pd.concat([g.mean(), g.sem().rename("time_compute_se")], axis=1).reset_index())
    b = pd.concat(parts)
    styles = {"ReCP": (BLUE, "o", "-"), "R-INLA (eb)": (ORANGE, "s", "--"), "MCMC": (DARKRED, "D", "-."), "VI": (AQUA, "^", ":")}
    labels = {"ReCP": "ReCP", "R-INLA (eb)": "INLA", "MCMC": "MCMC", "VI": "VI"}
    fig, ax = plt.subplots(figsize=(3.25, height))
    for method, (col, marker, ls) in styles.items():
        d = b[b.method == method].sort_values("n_bins")
        if len(d):
            ax.errorbar(d.n_bins**2, d.time_compute, yerr=d.time_compute_se, color=col, marker=marker, ms=4,
                        lw=1.5, ls=ls, capsize=0, label=labels[method])
    ax.axhline(budget, color="#999", lw=0.8)
    ax.text(800, budget - 25, f"{budget:.0f}\\,s budget", fontsize=7, color="#555", ha="left", va="top")
    ax.set_xscale("log")
    ax.set_xlabel("number of bins $K$")
    ax.set_ylabel("time (s)")
    ax.set_xlim(700, 3.6e5)
    ax.set_ylim(0, budget * 1.05)
    ax.set_yticks([0, 250, 500, 750, 1000])
    ax.grid(True, which="major")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.6, 0.97), borderaxespad=0.1,
              labelspacing=0.2, ncol=2, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "scaling.pdf"), backend="pgf")


def map_colorbar(fig, im, cax, label):
    """Colour bar of a map.  Log scale: ticks at 1, 2, 5 times powers of ten written as plain numbers."""
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FixedLocator, NullLocator
    cb = fig.colorbar(im, cax=cax)
    if not isinstance(im.norm, LogNorm):
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_visible(False)
        cb.set_label(label, fontsize=7)
        return cb
    lo, hi = im.norm.vmin, im.norm.vmax
    ticks = [m * 10.0**k for k in range(-3, 3) for m in (1, 2, 5) if lo <= m * 10.0**k <= hi]
    if len(ticks) < 3:                                                   # narrow range: finer ticks
        ticks = [t for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.5, 2) if lo <= t <= hi]
    cb.ax.yaxis.set_major_locator(FixedLocator(ticks))
    cb.ax.yaxis.set_minor_locator(NullLocator())
    cb.ax.set_yticklabels([f"${t:g}$" for t in ticks])
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    cb.set_label(label, fontsize=7)
    return cb


SPATSTAT_MAIN = ("bei", "gorillas", "lansing")
FINEST = {"bei": 200, "lansing": 128, "gorillas": 128}          # finest grid of each pattern (bins along the longer side)


def figure_spatstat(names=SPATSTAT_MAIN, fname="spatstat.pdf", log=False):
    """Figure 3 (and its appendix version): for each point pattern, the events, and the posterior median of the
    intensity (expected events per bin) from ReCP and R-INLA (plug-in), fitted on all the counts, on a colour scale shared within
    each row: linear from 0 to the 99th percentile of both maps (default), or logarithmic (log=True)."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
    cmap = LinearSegmentedColormap.from_list("seq", MAP_COLOURS)
    cmap.set_bad("white")
    E2 = os.path.join(ROOT, "experiments", "E2")
    label = {name: rf"\texttt{{{name}}}" for name in FINEST}
    paths = [(name, os.path.join(E2, "output", f"maps_{name}_{FINEST[name]}.npz")) for name in names]
    maps = [(name, np.load(path)) for name, path in paths if os.path.exists(path)]      # datasets not run yet: skipped
    if not maps:
        return
    aspect = [float(m["n2"]) / float(m["n1"]) for _, m in maps]
    fig = plt.figure(figsize=(6.8, 0.25 + 2.2 * sum(aspect)))
    gs = fig.add_gridspec(len(maps), 4, height_ratios=aspect, width_ratios=[1, 1, 1, 0.05], wspace=0.06, hspace=0.12)
    for i, (name, m) in enumerate(maps):
        n1, n2 = int(m["n1"]), int(m["n2"])
        x0, x1, y0, y1 = m["extent"]
        outside = (m["frac"] == 0).reshape(n1, n2)
        per_bin = m["y"].sum() / m["frac"].sum()      # average intensity: events per whole bin inside the window
        img = lambda v: np.ma.masked_where(outside, per_bin * np.asarray(v).reshape(n1, n2)).T
        lo, hi = np.quantile(np.r_[m["recp_med"], m["inla_eb_med"]][np.r_[~outside.ravel(), ~outside.ravel()]], [0.01, 0.99]) * per_bin
        norm = LogNorm(max(lo, 1e-2), hi) if log else Normalize(0.0, hi)
        pts = pd.read_csv(os.path.join(E2, "data", f"{name}_points.csv"))[["x", "y"]].to_numpy()
        w = pd.read_csv(os.path.join(E2, "data", f"{name}_window.csv"))
        rings = [g[["x", "y"]].to_numpy() for _, g in w.groupby("ring")]
        ref = np.concatenate(rings)
        origin, scale = ref.min(axis=0), (ref.max(axis=0) - ref.min(axis=0)).max()
        for j, (title, v) in enumerate([("events", None), ("ReCP", m["recp_med"]), ("INLA", m["inla_eb_med"])]):
            ax = fig.add_subplot(gs[i, j])
            if v is None:
                for r in rings:
                    rr = (np.vstack([r, r[:1]]) - origin) / scale
                    ax.plot(rr[:, 0], rr[:, 1], color="#888", lw=0.5)
                p = (pts - origin) / scale
                ax.scatter(p[:, 0], p[:, 1], s=min(2.0, 600 / len(p)), color="#222", lw=0, rasterized=True)
                ax.set_ylabel(f"{label[name]} ({len(pts)} events)", fontsize=8)
            else:
                im = ax.imshow(img(v), origin="lower", extent=(x0, x1, y0, y1), cmap=cmap, norm=norm,
                               interpolation="nearest", rasterized=True)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=9)
        map_colorbar(fig, im, fig.add_subplot(gs[i, 3]), "events per bin")
    fig.savefig(os.path.join(OUT, fname), bbox_inches="tight", dpi=300, backend="pgf")


E5_ROWS = [("porto_all", 256, "Porto pick-ups"), ("dc_theft", 128, "DC thefts"), ("dc_robbery", 128, "DC robberies")]


def figure_realdata_maps(rows=E5_ROWS):
    """Appendix: Porto and Washington DC (E5) on their finest grids.  For each, the observed counts and the posterior
    median of the intensity (expected events per bin) from ReCP and R-INLA (plug-in), fitted on all the counts, on a
    logarithmic colour scale shared within each row (from the 1st percentile of both maps, at least 0.01, to their
    99.9th percentile; counts of zero take the lightest colour)."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.ticker import FixedLocator
    cmap = LinearSegmentedColormap.from_list("seq", MAP_COLOURS + ["#0d2f57"])   # darker end: the counts are very skewed
    cmap.set_bad("white")
    E5 = os.path.join(ROOT, "experiments", "E5")
    maps = [np.load(os.path.join(E5, "output", f"maps_{name}_{n}.npz")) for name, n, _ in rows]
    aspect = [(m["extent"][3] - m["extent"][2]) / (m["extent"][1] - m["extent"][0]) for m in maps]
    fig = plt.figure(figsize=(6.8, 0.25 + 2.1 * sum(aspect)))
    gs = fig.add_gridspec(len(rows), 4, height_ratios=aspect, width_ratios=[1, 1, 1, 0.05], wspace=0.06, hspace=0.1)
    for i, ((name, n, label), m) in enumerate(zip(rows, maps)):
        n1, n2 = int(m["n1"]), int(m["n2"])
        x0, x1, y0, y1 = m["extent"]
        outside = (m["frac"] == 0).reshape(n1, n2)
        per_bin = m["y"].sum() / m["frac"].sum()      # average intensity: events per whole bin inside the window
        both = np.r_[m["recp_med"], m["inla_eb_med"]][np.r_[~outside.ravel(), ~outside.ravel()]] * per_bin
        lo, hi = np.quantile(both, [0.01, 0.999])
        norm_ = LogNorm(max(lo, 1e-2), hi)
        img = lambda v: np.ma.masked_where(outside, np.maximum(np.asarray(v).reshape(n1, n2), norm_.vmin)).T
        w = pd.read_csv(os.path.join(E5, "data", f"{name}_window.csv"))
        rings = [g[["x", "y"]].to_numpy() for _, g in w.groupby("ring")]
        ref = np.concatenate(rings)
        origin, scale = ref.min(axis=0), (ref.max(axis=0) - ref.min(axis=0)).max()
        panels = [("counts", m["y"]), ("ReCP", per_bin * m["recp_med"]), ("INLA", per_bin * m["inla_eb_med"])]
        for j, (title, v) in enumerate(panels):
            ax = fig.add_subplot(gs[i, j])
            im = ax.imshow(img(v), origin="lower", extent=(x0, x1, y0, y1), cmap=cmap, norm=norm_,
                           interpolation="nearest", rasterized=True)
            for r in rings:                                                                   # outline of the region
                rr = (np.vstack([r, r[:1]]) - origin) / scale
                ax.plot(rr[:, 0], rr[:, 1], color="#888", lw=0.5)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{label}\n({thousands(m['y'].sum())})", fontsize=8)
            if i == 0:
                ax.set_title(title, fontsize=9)
        cb = map_colorbar(fig, im, fig.add_subplot(gs[i, 3]), "events per bin")
        ticks = [t for t in (0.01, 0.1, 1, 10, 100, 1000) if norm_.vmin <= t <= norm_.vmax]   # powers of ten only
        cb.ax.yaxis.set_major_locator(FixedLocator(ticks))
        cb.ax.set_yticklabels([f"${t:g}$" for t in ticks])
    fig.savefig(os.path.join(OUT, "realdata_maps.pdf"), bbox_inches="tight", dpi=300, backend="pgf")


def thousands(v):
    """v rounded to an integer, with LaTeX thousands separators: 4302.1 -> 4{,}302."""
    return f"{v:,.0f}".replace(",", "{,}")


BCI_SPECIES = [("hybapr", "Pombalia prunifolia"), ("faraoc", "Faramea occidentalis")]


def figure_bci_species(grid="1000x500", species=BCI_SPECIES):
    """Figure 4: Barro Colorado Island, two species of census 6 on the given grid (one row each): the trees, and the
    posterior median of the intensity (trees per hectare) from ReCP and R-INLA (plug-in), fitted on all the counts, with
    their compute times; one linear colour scale for the four maps, from 0 to their 99th percentile."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    cmap = LinearSegmentedColormap.from_list("forest", FOREST_COLOURS)
    E3 = os.path.join(ROOT, "experiments", "E3")
    bases = [os.path.join(E3, "output", f"exp3_{code}_{grid}") for code, _ in species]
    if not all(os.path.exists(b + "_maps.npz") for b in bases):
        print("bci_species.pdf skipped: run experiments/E3/exp3.py --pattern <species> first")
        return
    maps = [np.load(b + "_maps.npz") for b in bases]
    times = [pd.read_csv(b + "_full.csv").set_index("method")["time_compute"] for b in bases]
    trees = pd.read_csv(os.path.join(E3, "data", "bci_census6.csv"), usecols=["sp", "gx", "gy", "status"])
    trees = trees[(trees["status"] == "A") & trees["gx"].notna() & trees["gy"].notna()]
    n1, n2 = int(maps[0]["n1"]), int(maps[0]["n2"])
    x0, x1, y0, y1 = maps[0]["extent"]
    per_ha = [(trees["sp"] == code).sum() / BCI_HECTARES for code, _ in species]     # average intensity of each species
    hi = np.quantile(np.concatenate([a * m[k] for m, a in zip(maps, per_ha) for k in ("recp_med", "inla_eb_med")
                                     if k in m]), 0.99)
    norm = Normalize(0.0, hi)
    fig = plt.figure(figsize=(6.8, 2.5))
    gs = fig.add_gridspec(len(species), 4, width_ratios=[1, 1, 1, 0.04], wspace=0.06, hspace=0.32)
    for i, ((code, name), m, t, a) in enumerate(zip(species, maps, times, per_ha)):
        pts = trees.loc[trees["sp"] == code, ["gx", "gy"]].to_numpy() / 1000.0     # metres -> rescaled coordinates
        panels = [(f"{thousands(len(pts))} trees", None, None),
                  ("ReCP", m["recp_med"] if "recp_med" in m else None, "ReCP"),
                  ("INLA", m["inla_eb_med"] if "inla_eb_med" in m else None, "R-INLA (eb)")]
        for j, (title, v, method) in enumerate(panels):
            ax = fig.add_subplot(gs[i, j])
            if j == 0:
                ax.scatter(pts[:, 0], pts[:, 1], s=0.25, c="#1f4f24", marker=".", linewidths=0, rasterized=True)
                ax.set_ylabel(rf"\textit{{{name.split()[0]}}}", fontsize=9)
            elif v is None:
                ax.text(0.5, 0.5, "not run", ha="center", va="center", transform=ax.transAxes, color="#888", fontsize=8)
            else:
                im = ax.imshow(a * np.asarray(v).reshape(n1, n2).T, origin="lower", extent=(x0, x1, y0, y1), cmap=cmap,
                               norm=norm, interpolation="nearest", rasterized=True)
                if method in t and np.isfinite(t[method]):
                    title = rf"{title}: {thousands(t[method])}\,s"
            ax.set_title(title, fontsize=8, pad=2)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(j == 0)
                sp_.set_color("#bbb")
                sp_.set_linewidth(0.5)
    map_colorbar(fig, im, fig.add_subplot(gs[:, 3]), "intensity (trees per hectare)")
    fig.savefig(os.path.join(OUT, "bci_species.pdf"), bbox_inches="tight", dpi=300, backend="pgf")



def implied_priors(c=1.0, sigma=1.0):
    """Prior on the intensity r (in units of the average intensity) implied by a Gaussian on u at one location, truncated to
    the u that give r >= 0 and renormalised, as in the methods (eq:link; App. identity).  With u = g(r),
        pi(u) = N(u; mu, s^2) 1{u admissible} / Z,     p(r) = N(g(r); mu, s^2) |g'(r)| 1{r >= 0} / Z,
    mu = g(1), the value of u where r = 1, and s = sigma |g'(1)|, so that the priors have the same spread at r = 1:
        log             g(r) = log r       admissible: every u     Z = 1
        offset inverse  g(r) = 1/(r + c)   admissible: 0 < u <= 1/c, i.e. 1{0 < 1/(r + c) <= 1/c} = 1{r >= 0}
                                           Z = Phi((1/c - mu)/s) - Phi(-mu/s)
        identity        g(r) = r           admissible: u > 0       Z = Phi(mu/s)
    (an offset on the identity link, g(r) = r + c with u >= c, gives the same prior).
    Returns name: (density p for r >= 0, mu, s, truncated mass 1 - Z)."""
    pri = {}
    mu, s = 0.0, sigma
    pri["log"] = (lambda r, mu=mu, s=s: norm.pdf(np.log(np.maximum(r, 1e-300)), mu, s) / np.maximum(r, 1e-300),
                  mu, s, 0.0)
    mu, s = 1 / (1 + c), sigma / (1 + c) ** 2
    out = norm.cdf(0, mu, s) + norm.sf(1 / c, mu, s)
    pri["offset inverse"] = (lambda r, mu=mu, s=s, z=1 - out: norm.pdf(1 / (r + c), mu, s) / (r + c) ** 2 / z,
                             mu, s, out)
    mu, s = 1.0, sigma
    out = norm.cdf(0, mu, s)
    pri["identity"] = (lambda r, mu=mu, s=s, z=1 - out: norm.pdf(r, mu, s) / z, mu, s, out)
    return pri


def figure_priors(xmax=8.0):
    """Prior on lambda (average intensity 1) under the log, offset inverse (c = 0.5 and 1) and identity links (implied_priors),
    zero on the grey region lambda < 0, so the truncation shows as a step at 0; inset: the same densities on a log
    scale.  3.25 in wide, for one column (text at 9 pt)."""
    p05, p1 = implied_priors(0.5), implied_priors(1.0)
    curves = [("log", p1["log"][0], dict(color=ORANGE, ls="--")),
              (r"reciprocal, $c = 0.5$", p05["offset inverse"][0], dict(color=LIGHTBLUE, ls="-.")),
              (r"reciprocal, $c = 1$", p1["offset inverse"][0], dict(color=BLUE, ls="-")),
              ("identity", p1["identity"][0], dict(color=DARKRED, ls=":"))]
    r = np.concatenate([np.linspace(-1, -1e-9, 50), np.linspace(0, xmax, 4001)])
    r_tail = np.linspace(1e-3, 20, 2001)
    fig, ax = plt.subplots(figsize=(3.25, 2.0))
    ax.axvspan(-1, 0, color="0.92", lw=0, zorder=0)
    ins = ax.inset_axes([0.52, 0.14, 0.45, 0.30])
    for label, dens, style in curves:
        p = np.zeros_like(r)
        p[r >= 0] = dens(r[r >= 0])
        ax.plot(r, p, lw=1.8, label=label, **style)
        ins.plot(r_tail, dens(r_tail), lw=1.3, **style)
    ax.set_xlim(-1, xmax)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel(r"intensity $\lambda(\mathbf{x})$")
    ax.set_ylabel("prior density")
    ax.set_yticks(np.arange(0, 0.81, 0.2))
    ax.legend(frameon=False, fontsize=8, loc="upper right", handlelength=2.4, borderaxespad=0.0,
              labelspacing=0.2)
    ins.set_yscale("log")
    ins.set_xlim(0, 20)
    ins.set_ylim(1e-4, 1.5)
    ins.minorticks_off()
    ins.set_xticks([0, 10, 20])
    ins.set_yticks([1e-3, 1e-1])
    ins.set_yticklabels([r"$10^{-3}$", r"$10^{-1}$"])
    ins.tick_params(labelsize=7, length=2, pad=1)
    ins.set_title("tails (log scale)", fontsize=7, pad=2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "priors.pdf"), backend="pgf")


def figure_teaser_bci(species=("hybapr", "Pombalia prunifolia"), zoom=(100, 300, 330, 430), figw=3.25):
    """Figure 1 (one column): one species of Barro Colorado Island on 1000 x 500 bins of 1 m.  Top: the trees of the
    species on the whole plot, with the zoom window outlined and a 100 m scale bar; bottom: the posterior median of the
    intensity (trees per hectare) from ReCP (left) and R-INLA (plug-in, right) inside the window zoom = (x0, x1, y0, y1) in
    metres, fitted on all the trees, with their compute times; lines join the window to the two zooms.  One linear
    colour scale (bar at the bottom), from 0 to the 99th percentile of both maps inside the window."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import ConnectionPatch, Rectangle
    code, name = species
    E3 = os.path.join(ROOT, "experiments", "E3")
    base = os.path.join(E3, "output", f"exp3_{code}_1000x500")
    if not os.path.exists(base + "_maps.npz"):
        print(f"teaser_bci.pdf skipped: run experiments/E3/exp3.py --grid 1000x500 --pattern {code} first")
        return
    m = np.load(base + "_maps.npz")
    t = pd.read_csv(base + "_full.csv").set_index("method")["time_compute"]
    trees = pd.read_csv(os.path.join(E3, "data", "bci_census6.csv"), usecols=["sp", "gx", "gy", "status"])
    trees = trees[(trees["status"] == "A") & (trees["sp"] == code) & trees["gx"].notna() & trees["gy"].notna()]
    pts = trees[["gx", "gy"]].to_numpy() / 1000.0                       # metres -> rescaled coordinates
    per_ha = len(pts) / BCI_HECTARES                                    # average intensity, trees per hectare
    n1, n2 = int(m["n1"]), int(m["n2"])
    x0, x1, y0, y1 = m["extent"]
    z = np.array(zoom, float) / 1000.0
    window = lambda v: per_ha * np.asarray(v).reshape(n1, n2)[zoom[0]:zoom[1], zoom[2]:zoom[3]]   # 1 m bins: index = metres
    hi = np.quantile(np.concatenate([window(m["recp_med"]).ravel(), window(m["inla_eb_med"]).ravel()]), 0.99)
    norm_ = Normalize(0.0, hi)
    cmap = LinearSegmentedColormap.from_list("forest", FOREST_COLOURS)
    minutes = lambda s: rf"{s / 60:.0f}\,min" if s >= 600 else rf"{s / 60:.1f}\,min"
    # layout in inches, top to bottom: title, trees (2:1, narrower than the figure, centred), gap for the lines, the two
    # zooms (2:1) side by side with their titles, colour bar
    TS, LS, LW = 9, 8, 0.45                                              # font sizes (titles, labels), black lines
    TITLE, LINES, HGAP, CB, CBLAB, WT = 0.2, 0.22, 0.12, 0.06, 0.34, 2.55
    wz = (figw - HGAP) / 2
    ht, hz = WT / 2, wz / 2
    yz = CBLAB + CB + 0.08                                               # bottom of the zooms
    yt = yz + hz + TITLE + LINES                                         # bottom of the trees panel
    figh = yt + ht + TITLE
    fig = plt.figure(figsize=(figw, figh))
    F = lambda x, y, w, h: [x / figw, y / figh, w / figw, h / figh]
    cax = fig.add_axes(F(0, CBLAB, figw, CB))
    ax_d = fig.add_axes(F(0, yz, wz, hz))
    ax_i = fig.add_axes(F(wz + HGAP, yz, wz, hz))
    ax_t = fig.add_axes(F((figw - WT) / 2, yt, WT, ht))
    ax_t.scatter(pts[:, 0], pts[:, 1], s=0.12, c="#1f4f24", marker=".", linewidths=0, rasterized=True)
    ax_t.add_patch(Rectangle((z[0], z[2]), z[1] - z[0], z[3] - z[2], fill=False, ec="#222", lw=LW, zorder=3))
    ax_t.set_xlim(x0, x1)
    ax_t.set_ylim(y0, y1)
    ax_t.set_title(rf"\textit{{{name}}} ({thousands(len(pts))} trees)", fontsize=TS, pad=3)
    ax_t.plot([x1 - 0.13, x1 - 0.03], [y1 - 0.035] * 2, color="#222", lw=1.0, solid_capstyle="butt", zorder=4)
    ax_t.text(x1 - 0.08, y1 - 0.05, r"100\,m", ha="center", va="top", fontsize=LS - 1, color="#222", zorder=4,
              bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))
    for ax, label, method, key in [(ax_d, "ReCP", "ReCP", "recp_med"), (ax_i, "INLA", "R-INLA (eb)", "inla_eb_med")]:
        im = ax.imshow(per_ha * np.asarray(m[key]).reshape(n1, n2).T, origin="lower", extent=(x0, x1, y0, y1), cmap=cmap,
                       norm=norm_, interpolation="nearest", rasterized=True)
        ax.set_xlim(z[0], z[1])
        ax.set_ylim(z[2], z[3])
        ax.set_title(rf"{label}: {minutes(t[method])}", fontsize=TS, pad=3)
    for ax in (ax_t, ax_d, ax_i):
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(True)
            sp_.set_linewidth(0.5 if ax is ax_t else LW)
            sp_.set_color("#bbb" if ax is ax_t else "#222")
    # window -> the outer top corners of the two zooms
    for (xa, ya), ax, xb in [((z[0], z[2]), ax_d, 0.0), ((z[1], z[2]), ax_i, 1.0)]:
        fig.add_artist(ConnectionPatch((xa, ya), (xb, 1.0), coordsA="data", coordsB="axes fraction", axesA=ax_t,
                                       axesB=ax, color="#222", lw=LW))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=LS)
    cb.outline.set_visible(False)
    cb.set_label("intensity (trees per hectare)", fontsize=LS)
    fig.savefig(os.path.join(OUT, "teaser_bci.pdf"), bbox_inches="tight", pad_inches=0.02, dpi=300, backend="pgf")


REALDATA = [  # (label, family colour, marker, cv-runs file relative to experiments/)
    (r"\texttt{bei}", BLUE, "o", "E2/output/exp2a_cv_runs.csv"),
    (r"\texttt{gorillas}", BLUE, "^", "E2/output/exp2c_cv_runs.csv"),
    (r"\texttt{lansing}", BLUE, "s", "E2/output/exp2b_cv_runs.csv"),
    ("Porto, all", ORANGE, "o", "E5/output/exp5d_cv_runs.csv"),
    ("Porto, 20k", ORANGE, "^", "E5/output/exp5a_cv_runs.csv"),
    ("DC theft", AQUA, "o", "E5/output/exp5b_cv_runs.csv"),
    ("DC robbery", AQUA, "^", "E5/output/exp5c_cv_runs.csv"),
    (r"\textit{Pombalia}", DARKRED, "o", "E3/output/exp3_hybapr_500x250_cv_runs.csv"),
    (r"\textit{Faramea}", DARKRED, "^", "E3/output/exp3_faraoc_500x250_cv_runs.csv"),
]


def realdata_gaps():
    """Per dataset and grid: average events per bin, and the held-out NLPD of ReCP minus that of R-INLA (plug-in),
    paired by thinning split: mean and standard error over the splits."""
    rows = []
    for label, colour, marker, rel in REALDATA:
        d = pd.read_csv(os.path.join(ROOT, "experiments", rel))
        d = d[d["status"] == "ok"].assign(nlpd=lambda x: -x["log_score"])
        K = "K_inside" if "K_inside" in d else "K"
        for n1, g in d.groupby("n1"):
            nl = g.pivot(index="split", columns="method", values="nlpd")
            gap = nl["ReCP"] - nl["R-INLA (eb)"]
            rows.append(dict(label=label, colour=colour, marker=marker, n1=n1, ev=g["events"].iloc[0] / g[K].iloc[0],
                             gap=gap.mean(), se=gap.std(ddof=1) / np.sqrt(gap.count()), n=gap.count()))
    return pd.DataFrame(rows)


def figure_realdata():
    """Section 4.4: held-out NLPD of ReCP minus that of R-INLA (plug-in) on every real dataset and grid, against the
    average number of events per bin: mean over the 10 thinning splits with 95% intervals (paired by split).  Below
    zero, ReCP predicts better.  Grids of one dataset are joined by a line.  The differences span two orders of
    magnitude and take both signs, so the vertical axis is symmetric logarithmic, linear within +-0.001."""
    t = realdata_gaps()
    fig, ax = plt.subplots(figsize=(3.25, 1.85))
    ax.axhline(0, color="#888", lw=0.8, ls="--", zorder=1)
    for label, g in t.groupby("label", sort=False):
        g = g.sort_values("ev")
        c, mk = g["colour"].iloc[0], g["marker"].iloc[0]
        ax.plot(g["ev"], g["gap"], color=c, lw=1.0, alpha=0.6, zorder=2)
        ax.errorbar(g["ev"], g["gap"], yerr=1.96 * g["se"], fmt=mk, color=c, ms=4.5, mec="white", mew=0.5, elinewidth=0.9,
                    capsize=0, zorder=3, label=label)
    ax.set_xscale("log")
    ax.set_xlim(0.04, 3000)                                              # room on the right for the two labels
    ax.set_xlabel("events per bin (average)", fontsize=8)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylim(-0.06, 0.012)
    ax.set_yticks([-1e-2, -1e-3, 0, 1e-3, 1e-2])
    ax.set_yticklabels([r"$-0.01$", r"$-0.001$", r"$0$", r"$0.001$", r"$0.01$"])
    ax.minorticks_off()
    ax.set_ylabel("NLPD difference\n" + r"(ReCP $-$ INLA)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(True, axis="y")
    # just above and below the zero line, at the right (x in axes coordinates, y in data coordinates)
    for label, va, dy in [(r"INLA better $\uparrow$", "bottom", 2.5), (r"ReCP better $\downarrow$", "top", -2.5)]:
        ax.annotate(label, xy=(0.99, 0), xycoords=ax.get_yaxis_transform(), xytext=(0, dy), textcoords="offset points",
                    ha="right", va=va, fontsize=7, color="#555")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.3), frameon=False, handletextpad=0.2,
              columnspacing=0.8, labelspacing=0.25)
    fig.savefig(os.path.join(OUT, "realdata.pdf"), bbox_inches="tight", pad_inches=0.02, backend="pgf")
    return t


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    figure_teaser_bci()
    figure_priors()
    figure_scaling()
    figure_realdata()
    figure_spatstat()
    figure_realdata_maps()
    figure_bci_species()
