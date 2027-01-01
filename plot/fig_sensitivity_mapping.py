#!/usr/bin/env python3
"""Main model-structure sensitivity figure (T1/2 mapping and 26 vs 27)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    mp = pd.read_csv(DATA / "nvc_mapping26.csv")
    mv = pd.read_csv(DATA / "nvc_model_versions.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.82, bottom=0.18, wspace=0.32)

    ax = axes[0]
    for m, color, lab in (("rdc", "#1d3557", r"$T_{1/2}\to R_{\rm dc}$"),
                          ("both", "#b5651d", "Both"),
                          ("diffusion", "#2a9d8f", "Diffusion term"),
                          ("none", "#8d99ae", "No T1/2 mapping")):
        sub = mp[(mp.version == "B_primary") & (mp.mapping == m)].sort_values("day")
        ax.plot(sub.day, sub["diameter_pct"], marker="o", ms=2.5, lw=1.2,
                color=color, label=lab)
    ax.axhline(0, color="black", lw=0.5, alpha=0.5)
    ax.set_xlim(2.5, 31)
    ax.set_xticks([3, 7, 14, 30])
    ax.set_xlabel("Exposure duration (days)")
    ax.set_ylabel("Basal diameter vs control (%)")
    ax.set_title(r"(a) Sensitivity of the $T_{1/2}$ mapping", loc="left", fontsize=10.5)
    ax.legend(loc="best", frameon=False)

    ax = axes[1]
    for model, color, lab in (("SMC26", "#1d3557", "26-state (primary)"),
                              ("EC27", "#b5651d", "27-state (sensitivity)")):
        sub = mv[(mv.model == model) & (mv.version == "B_primary") &
                 (mv.day.isin([3, 7, 14, 30]))].sort_values("day")
        ax.plot(sub.day, sub["diameter_pct"], marker="o", ms=2.5, lw=1.2,
                color=color, label=lab)
    ax.axhline(0, color="black", lw=0.5, alpha=0.5)
    ax.set_xlim(2.5, 31)
    ax.set_xticks([3, 7, 14, 30])
    ax.set_xlabel("Exposure duration (days)")
    ax.set_ylabel("Basal diameter vs control (%)")
    ax.set_title("(b) 26-state vs 27-state", loc="left", fontsize=10.5)
    ax.legend(loc="best", frameon=False)

    fig.savefig(FIG / "fig_sensitivity_mapping.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "fig_sensitivity_mapping.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / "fig_sensitivity_mapping.pdf")


if __name__ == "__main__":
    main()
