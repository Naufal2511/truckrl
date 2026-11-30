"""Figure 3: Phase B routing benchmark.

    python scripts/plot_phaseb.py [results/phaseb_bench_us.csv]

(a) Gap to the reference route per method, one panel per instance size: the exact optimum
    for n = 7, the best route any method found for n = 10 and 15. Dot = mean over
    instances, whisker = 95% CI. Values past the axis are drawn as an arrow at the edge
    with the value written beside it.
(b) Quality vs. compute at the largest size: mean gap against mean seconds per instance.
Writes results/phaseb_benchmark.png.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# reference palette (light mode, validated all-pairs for 3 slots); gray is recessive ink, not a series slot
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

ORDER = ["CaR + LS", "POMO+PIP top-4 + LS", "4 random starts + LS", "window_order+LS", "2: CaR", "1: POMO+PIP", "3: NeuOpt-lite", "POMO (no PIP)", "PyVRP (HGS, 1 s)",
         "rollout(window_order)", "window_order", "nearest_neighbour"]
LABEL = {"CaR + LS": "CaR + local search", "POMO+PIP top-4 + LS": "C1 top-4 + local search",
         "4 random starts + LS": "4 random starts + local search", "2: CaR": "C2  CaR", "1: POMO+PIP": "C1  POMO + PIP", "3: NeuOpt-lite": "C3  NeuOpt-lite",
         "POMO (no PIP)": "POMO, no PIP (ablation)", "PyVRP (HGS, 1 s)": "PyVRP (HGS, 1 s)",
         "rollout(window_order)": "Rollout (window order)", "window_order+LS": "Window order + local search",
         "window_order": "Window order", "nearest_neighbour": "Nearest neighbour"}
FAMILY = {"CaR + LS": "hybrid", "POMO+PIP top-4 + LS": "hybrid", "2: CaR": "learned", "1: POMO+PIP": "learned", "3: NeuOpt-lite": "learned",
          "POMO (no PIP)": "ablation", "PyVRP (HGS, 1 s)": "pyvrp"}
STYLE = {"hybrid": dict(c=AQUA, fill=True), "learned": dict(c=BLUE, fill=True), "ablation": dict(c=BLUE, fill=False),
         "pyvrp": dict(c=ORANGE, fill=True), "baseline": dict(c=MUTED, fill=True)}


# label offsets (points) in panel b, chosen so the clustered learned methods do not collide
OFFSET = {"1: POMO+PIP": (8, 8, "left"), "2: CaR": (8, -8, "left"), "POMO (no PIP)": (-9, 6, "right"),
          "window_order+LS": (-9, 4, "right"), "CaR + LS": (9, -2, "left"), "POMO+PIP top-4 + LS": (-9, -3, "right"),
          "4 random starts + LS": (-9, 7, "right")}


def style(m):
    return STYLE[FAMILY.get(m, "baseline")]


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def dot(ax, x, y, m, size=7):
    s = style(m)
    ax.plot(x, y, "o", ms=size, mfc=s["c"] if s["fill"] else SURFACE, mec=SURFACE if s["fill"] else s["c"],
            mew=2 if s["fill"] else 1.8, zorder=3)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/phaseb_bench_us.csv"
    df = pd.read_csv(path)
    df["gap_pct"] = 100 * df.gap
    sizes = sorted(df.n.unique())
    methods = [m for m in ORDER if m in set(df.method)]
    g = df.groupby(["n", "method"]).agg(gap=("gap_pct", "mean"), ci=("gap_pct", ci95), sec=("seconds", "mean"))

    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9,
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
                         "axes.titlecolor": INK, "text.color": INK})
    fig = plt.figure(figsize=(12, 7.4), facecolor=SURFACE)
    # an empty spacer column keeps panel b's axis label clear of panel a
    gs = fig.add_gridspec(1, len(sizes) + 2, width_ratios=[1] * len(sizes) + [0.22, 1.35], wspace=0.08)
    axes = [fig.add_subplot(gs[0, k]) for k in range(len(sizes))]
    xmax = 60.0      # the comparison of interest lives below 60%; the long tail is drawn as arrows
    y = np.arange(len(methods))[::-1]
    for k, (ax, n) in enumerate(zip(axes, sizes)):
        ax.set_facecolor(SURFACE)
        for yy, m in zip(y, methods):
            if (n, m) not in g.index:
                continue
            r = g.loc[(n, m)]
            lo, hi = r.gap - r.ci, r.gap + r.ci
            if r.gap > xmax:                                       # off the scale: arrow + value
                ax.annotate("", xy=(xmax, yy), xytext=(xmax * 0.9, yy),
                            arrowprops=dict(arrowstyle="-|>", color=style(m)["c"], lw=1.5))
                ax.text(xmax * 0.87, yy, f"{r.gap:.0f}%", ha="right", va="center", fontsize=8, color=INK2)
                continue
            ax.plot([max(lo, 0), min(hi, xmax)], [yy, yy], color=style(m)["c"], lw=2, solid_capstyle="round", zorder=2)
            dot(ax, r.gap, yy, m)
            if m in FAMILY or m.endswith("+ LS") or m == "window_order+LS":                 # label the methods the figure is about
                if hi < xmax * 0.85:
                    ax.text(hi + xmax * 0.02, yy, f"{r.gap:.1f}", va="center", fontsize=8, color=INK2)
                else:                                              # no room on the right: label left of the whisker
                    ax.text(max(lo, 0) - xmax * 0.02, yy, f"{r.gap:.1f}", ha="right", va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, len(methods) - 0.4)
        ax.set_yticks(y, [LABEL[m] for m in methods] if k == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ref = "vs. exact optimum" if n <= 8 else "vs. best found"
        ax.set_title(f"n = {n} stops\n{ref}", fontsize=9.5, loc="left", color=INK)
        ax.set_xlabel("gap (%)")
    axes[0].text(0, 1.11, "a   Gap to the reference route (mean, 95% CI; lower is better)",
                 transform=axes[0].transAxes, fontsize=10.5, fontweight="bold", color=INK)

    # (b) quality vs compute at the largest size
    n = sizes[-1]
    ax = fig.add_subplot(gs[0, -1])
    ax.set_facecolor(SURFACE)
    pts = g.loc[n].reindex([m for m in methods if (n, m) in g.index])
    for m, r in pts.iterrows():
        if r.gap > xmax * 1.6:                                    # off-scale baselines are in panel a
            continue
        dot(ax, max(r.sec, 1e-3), r.gap, m, size=8)
        dx, dy, ha = OFFSET.get(m, (7, 0, "left"))
        ax.annotate(LABEL[m].replace("  ", " "), (max(r.sec, 1e-3), r.gap), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8, color=INK2, ha=ha, va="center")
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if pts.sec.min() * 0.7 <= t <= pts.sec.max() * 3]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("seconds per instance (log)")
    ax.set_yscale("log")                                             # spreads the near-optimal cluster
    yt = [t for t in (1, 2, 5, 10, 20, 50, 100) if pts.gap[pts.gap <= xmax * 1.6].min() * 0.7 <= t <= pts.gap.max() * 1.4]
    ax.yaxis.set_major_locator(FixedLocator(yt)); ax.set_yticklabels([f"{t:g}" for t in yt])
    ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("gap (%, log)")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"n = {n} stops", fontsize=9.5, loc="left")
    ax.text(0, 1.11, "b   Quality vs. compute", transform=ax.transAxes, fontsize=10.5, fontweight="bold", color=INK)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi * 6)                                          # room for labels on the right

    # legend: family key
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], ls="", marker="o", ms=7, mfc=AQUA, mec=SURFACE, mew=2, label="Learned starts + local search"),
            Line2D([], [], ls="", marker="o", ms=7, mfc=BLUE, mec=SURFACE, mew=2, label="Learned (after published methods)"),
            Line2D([], [], ls="", marker="o", ms=7, mfc=SURFACE, mec=BLUE, mew=1.8, label="Ablation"),
            Line2D([], [], ls="", marker="o", ms=7, mfc=ORANGE, mec=SURFACE, mew=2, label="PyVRP (state-of-the-art classical)"),
            Line2D([], [], ls="", marker="o", ms=7, mfc=MUTED, mec=SURFACE, mew=2, label="Classical heuristics")]
    fig.legend(handles=keys, loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    n_inst = df.groupby("n").instance.nunique().min()
    fig.text(0.01, 0.045, f"US hours-of-service rules; {n_inst} held-out instances per size; every route re-scored by the "
             "full stochastic simulator (16 paired seeds).", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.84, bottom=0.17)
    out = "results/phaseb_benchmark.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
