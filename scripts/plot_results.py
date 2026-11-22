"""Figures from results/e1_fixed_rules.csv and results/e2_solvers.csv.

    python scripts/plot_results.py
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

R = Path("results")


def fig_e1():
    df = pd.read_csv(R / "e1_fixed_rules.csv")
    df["H"] = df.policy.str.replace("fixed", "").astype(float).replace(math.inf, 20.0)
    tab = df.groupby(["accident_model", "H"]).cost.mean().unstack(0)
    ax = tab.plot(marker="o", figsize=(6, 4))
    ax.set_xticks(list(tab.index))
    ax.set_xticklabels([("never" if h == 20 else f"{h:g}") for h in tab.index])
    ax.set_xlabel("rest every H hours of driving")
    ax.set_ylabel("mean trip cost ($)")
    ax.set_title("Phase 1: fixed rest rules across accident models")
    plt.tight_layout()
    plt.savefig(R / "e1_fixed_rules.png", dpi=150)
    plt.close()


def fig_e2():
    df = pd.read_csv(R / "e2_solvers.csv")
    g = df.groupby(["rules", "policy"]).agg(cost=("cost", "mean"), acc=("exp_accidents", "mean"),
                                            dur=("duration", "mean"))
    shown = g[g.cost < 20_000]
    vmin, vmax = shown.cost.min(), shown.cost.max()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, rules, title in zip(axes, ("none", "us", "eu"), ("no rules (phase 1)", "US HOS", "EU rules")):
        sub = g.loc[rules]
        sub = sub[sub.cost < 20_000]
        sc = ax.scatter(sub.dur, sub.acc * 1000, c=sub.cost, cmap="viridis_r", s=45, vmin=vmin, vmax=vmax)
        for pol, row in sub.iterrows():
            ax.annotate(pol, (row.dur, row.acc * 1000), fontsize=7, xytext=(4, 2), textcoords="offset points")
        ax.set_title(title)
        ax.set_xlabel("mean trip duration (h)")
    axes[0].set_ylabel("expected crashes per 1000 trips")
    fig.colorbar(sc, ax=axes, label="mean cost ($)", shrink=0.8)
    fig.suptitle("Delay vs. risk by solver (lower-left is better; colour = total cost)")
    plt.savefig(R / "e2_delay_vs_risk.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    fig_e1()
    fig_e2()
    print("wrote results/e1_fixed_rules.png, results/e2_delay_vs_risk.png")
