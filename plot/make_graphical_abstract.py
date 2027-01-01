#!/usr/bin/env python3
"""Graphical abstract for the JTB reframe."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
DATA = ROOT / "data"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 16,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    anchors = pd.read_csv(DATA / "ecs_anchor_folds.csv")
    t = anchors.time_d.to_numpy()
    alpha = anchors.alpha_fold.to_numpy()
    dstar = anchors.Dstar_fold.to_numpy()
    clear = 1.0 / anchors.T12half_fold.to_numpy()

    fig = plt.figure(figsize=(14.76, 8.57), dpi=100)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.9, 1.1], left=0.06, right=0.97, top=0.80, bottom=0.14, wspace=0.30)

    # left: input folds
    ax = fig.add_subplot(gs[0, 0])
    ax.axhline(1.0, color="#888888", lw=1.2)
    ax.plot(t, alpha, marker="o", ms=8, lw=2.5, color="#377eb8", label=r"$\alpha$ volume ratio")
    ax.plot(t, dstar, marker="s", ms=8, lw=2.5, color="#e66101", label=r"$D^*$ diffusion")
    ax.plot(t, clear, marker="^", ms=9, lw=2.5, color="#1b9e77", label=r"$T_{1/2}$ clearance")
    ax.set_xticks([3, 7, 14])
    ax.set_xlabel("Exposure (days)")
    ax.set_ylabel("Fold vs time-matched control")
    ax.set_title("Input folds: only clearance\ncrosses 1", loc="center")
    ax.legend(frameon=False, loc="lower left")

    # middle: sign condition
    ax = fig.add_subplot(gs[0, 1])
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.5, 0.78, r"$x_d=s_d\,f_d^{\,\gamma_d}$", ha="center", fontsize=28)
    ax.text(0.5, 0.60, r"$s_d>0,\ \gamma_d>0$", ha="center", fontsize=22, color="#444444")
    ax.annotate("", xy=(0.5, 0.50), xytext=(0.5, 0.30), arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(0.5, 0.22, r"$\mathrm{sign}(x_d-1)=\mathrm{sign}(f_d-1)$", ha="center", fontsize=24)
    ax.text(0.5, 0.06, "a single route flips sign\nonly if its fold crosses 1", ha="center", fontsize=17, color="#333333")

    # right: power
    ax = fig.add_subplot(gs[0, 2])
    pw = pd.read_csv(DATA / "power_summary_26_7d.csv")
    q = pw[pw.route == "T12"].set_index("output")
    labels = ["Basal\ndiameter", "K$^+$\namplitude", "K$^+$\nrecovery"]
    vals = [q.loc["D", "10.0"], q.loc["amp", "10.0"], q.loc["t", "10.0"]]
    bars = ax.bar(range(3), vals, color=["#888888", "#1b9e77", "#1b9e77"], alpha=0.9)
    ax.axhline(0.8, color="#777777", lw=1.2, ls="--")
    ax.text(2.42, 0.81, "80%", fontsize=15, color="#444444", va="bottom")
    ax.set_xticks(range(3)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"Power, $N=6$, CV=10%")
    ax.set_title("First experiment:\namplitude and recovery are testable", loc="center")

    fig.suptitle("What ECS measurements can and cannot identify about NVC", x=0.5, y=0.945, fontsize=30, fontweight="bold")
    fig.savefig(FIG / "Graphical_Abstract.png", dpi=100)
    fig.savefig(FIG / "Graphical_Abstract.pdf")
    plt.close(fig)
    print("wrote", FIG / "Graphical_Abstract.png")


if __name__ == "__main__":
    main()
