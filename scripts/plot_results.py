"""Figures from results/e1_fixed_rules.csv and the E2 evaluation.

    python scripts/plot_results.py

E2 uses results/improved_eval.csv (the 32-trip evaluation of scripts/eval_improved.py) when it exists,
otherwise results/e2_solvers.csv (the first 8-trip run of scripts/run_experiments.py).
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


LABEL = {"ft": "PPO fine-tuned", "ppo": "PPO", "rollout(ft)": "rollout(PPO fine-tuned)", "rollout(ppo)": "rollout(PPO)",
         "rule": "driver + break rule", "dp": "DP reference", "never_rest": "never rest", "fixed8": "rest every 8 h",
         "us_driver": "US driver", "eu_driver": "EU driver", "rollout(us_driver)": "rollout(driver)",
         "rollout(eu_driver)": "rollout(driver)", "rollout(fixed8)": "rollout(every 8 h)"}
FAMILY = [("DP reference", "#00b894", lambda p: p == "dp"), ("rollout", "#f47230", lambda p: p.startswith("rollout")),
          ("PPO", "#257de0", lambda p: p in ("ppo", "ft", "bc")), ("rule-based", "#868d96", lambda p: True)]


def _family(pol):
    return next((name, c) for name, c, f in FAMILY if f(pol))


def _place_labels(ax, pts, labels):
    """Put each label next to its point where it overlaps no other label or point (greedy)."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    taken = [ax.transData.transform(p) for p in pts]
    boxes = []
    for (x, y), lab in sorted(zip(pts, labels), key=lambda t: -t[0][1]):
        for dx, dy, ha, va in ((6, 0, "left", "center"), (-6, 0, "right", "center"), (0, 7, "center", "bottom"),
                               (0, -7, "center", "top"), (6, 9, "left", "bottom"), (6, -9, "left", "top"),
                               (-6, 9, "right", "bottom"), (-6, -9, "right", "top"), (0, 16, "center", "bottom"),
                               (0, -16, "center", "top"), (14, -20, "left", "top"), (-14, -20, "right", "top"),
                               (14, 20, "left", "bottom"), (-14, 20, "right", "bottom")):
            t = ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=7.5)
            bb = t.get_window_extent(r).expanded(1.04, 1.15)
            ax_bb = ax.get_window_extent(r)
            hit = any(bb.overlaps(b) for b in boxes) or any(bb.contains(px, py) for px, py in taken) \
                or bb.x0 < ax_bb.x0 or bb.x1 > ax_bb.x1 or bb.y0 < ax_bb.y0 or bb.y1 > ax_bb.y1
            if not hit:
                boxes.append(bb)
                if abs(dx) + abs(dy) > 12:          # a label away from its point gets a thin leader line
                    t.remove()
                    ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=7.5,
                                arrowprops=dict(arrowstyle="-", lw=0.6, color="#868d96", shrinkA=0, shrinkB=3))
                break
            t.remove()
        else:
            ax.annotate(lab, (x, y), xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=7.5)


def fig_e2():
    src = R / "improved_eval.csv"
    df = pd.read_csv(src if src.exists() else R / "e2_solvers.csv")
    g = df.groupby(["rules", "policy"]).agg(cost=("cost", "mean"), acc=("exp_accidents", "mean"),
                                            dur=("duration", "mean"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, rules, title in zip(axes, ("none", "us", "eu"), ("No HOS rules", "US rules", "EU rules")):
        sub = g.loc[rules]
        sub = sub[sub.cost < 20_000]
        for pol, row in sub.iterrows():
            _, c = _family(pol)
            ax.scatter(row.dur, row.acc * 1000, s=46, color=c, edgecolor="white", linewidth=1.2, zorder=3)
        span = sub.dur.max() - sub.dur.min()
        ax.set_xlim(sub.dur.min() - 0.8 * span - 0.15, sub.dur.max() + 0.5 * span + 0.1)
        ax.set_ylim(1.5, max(4.4, g.acc.max() * 1000 + 0.6))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("mean trip duration (h)")
        ax.grid(color="#e8eaed", linewidth=0.8, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        _place_labels(ax, [(row.dur, row.acc * 1000) for _, row in sub.iterrows()],
                      [f"{LABEL.get(p, p)} (${row.cost:,.0f})" for p, row in sub.iterrows()])
    axes[0].set_ylabel("expected crashes per 1000 trips")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markeredgecolor="white", markersize=8, label=n)
               for n, c, _ in FAMILY]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.04, "Mean over 32 held-out trips x 10 runs; mean total cost in brackets. Lower is safer.",
             ha="center", fontsize=8.5, color="#5c636d")
    plt.savefig(R / "e2_delay_vs_risk.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    fig_e1()
    fig_e2()
    print("wrote results/e1_fixed_rules.png, results/e2_delay_vs_risk.png")
