#!/usr/bin/env python3
"""Generate the main noise/CV/power figure for the JTB reframe."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
    "axes.titlesize": 11.5,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
COL = {"alpha": "#377eb8", "Dstar": "#e66101", "T12": "#1b9e77"}
LBL = {"alpha": r"$\alpha\to$ volume ratio", "Dstar": r"$D^*\to$ diffusion", "T12": r"$T_{1/2}\to$ clearance"}
OUT_LBL = {"D": "Basal diameter", "amp": "K$^+$ amplitude", "t": "K$^+$ recovery"}


def main():
    ns = pd.read_csv(DATA / "noise_sensitivity_fit.csv")
    ns = ns[ns.model == "26-state"]
    pw = pd.read_csv(DATA / "power_table_26.csv")
    ps = pd.read_csv(DATA / "power_summary_26_7d.csv")

    fig = plt.figure(figsize=(10.4, 3.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.15],
                          left=0.07, right=0.985, top=0.82, bottom=0.14, wspace=0.30)

    # (a) noise scan
    ax = fig.add_subplot(gs[0, 0])
    for route in ("alpha", "Dstar", "T12"):
        q = ns[ns.route == route].sort_values("noise_pct")
        y = np.maximum(q.AIC_weight.to_numpy(), 1e-6)
        ax.plot(q.noise_pct, y, marker="o", ms=4, lw=1.6,
                color=COL[route], label=LBL[route])
    ax.set_yscale("log")
    ax.set_yticks([1e-6, 1e-3, 1e-1, 1])
    ax.set_yticklabels(["$<10^{-6}$", "$10^{-3}$", "$10^{-1}$", "1"])
    ax.axvline(5, color="#777777", lw=0.8, ls="--")
    ax.axvline(20, color="#777777", lw=0.8, ls=":")
    ax.set_xlabel("Assumed noise (% of control)")
    ax.set_ylabel("AIC weight")
    ax.set_xticks([1, 5, 10, 20])
    ax.set_title("(a) Noise scan (26-state)", loc="left", fontweight="bold")
    ax.text(5.3, 2e-1, "5% working\nassumption", fontsize=8, color="#444")
    ax.text(15.0, 3e-2, "20%:\nrejection weakens", fontsize=8, color="#444")
    ax.legend(loc="lower right", frameon=False, fontsize=8)

    # (b) power vs CV for T1/2 isolated
    ax = fig.add_subplot(gs[0, 1])
    q = pw[(pw.route == "T12") & (pw.duration_d == 7) & (pw.model_scale == "26-state route-isolated")]
    for out, ls in zip(("D", "amp", "t"), ("-", "--", ":")):
        sub = q[q.output == out].sort_values("cv_pct")
        ax.plot(sub.cv_pct, sub.power_n6, marker="o", ms=4, lw=1.6, ls=ls,
                color="#1b9e77" if out != "D" else "#444444", label=OUT_LBL[out])
    ax.axhline(0.8, color="#777777", lw=0.8, ls="--")
    ax.set_xlabel("Coefficient of variation (%)")
    ax.set_ylabel(r"Power, $N=6$")
    ax.set_xticks([5, 10, 20])
    ax.set_ylim(0, 1.05)
    ax.set_title(r"(b) $T_{1/2}$ route, 7 d (26-state)", loc="left", fontweight="bold")
    ax.legend(loc="center right", frameon=False, fontsize=8)

    # (c) required sample size at CV=10%
    ax = fig.add_subplot(gs[0, 2])
    order = ["T12", "alpha", "Dstar"]
    outs = ["D", "amp", "t"]
    ypos = np.arange(len(order) * len(outs))
    labels, vals, colors = [], [], []
    for i, route in enumerate(order):
        for j, out in enumerate(outs):
            r = ps[(ps.route == route) & (ps.output == out)].iloc[0]
            val = r.required_n_80pct
            if not np.isfinite(val) or val <= 0:
                val = 200000.0
            labels.append(route)
            vals.append(val)
            colors.append(COL[route] if route == "T12" else "#999999")
    ypos = np.arange(len(labels))
    ax.barh(ypos, vals, color=colors, alpha=0.85, height=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("Required animals / group (80% power, CV=10%)")
    ax.set_yticks([])
    for yi, (lab, val) in enumerate(zip(labels, vals)):
        if lab == "T12":
            ax.text(val * 1.08, yi, f"{val:.0f}", va="center", fontsize=8)
    # row labels: only label the T12 row group on the right
    ax.text(1.5, ypos[2] + 0.4, "T1/2", va="center", fontsize=9, color="#1b9e77")
    ax.text(1.5, ypos[5] + 0.4, r"$\alpha$ / $D^*$", va="center", fontsize=9, color="#666666")
    ax.set_xlim(0.8, 3e5)
    ax.set_title("(c) Required sample size (26-state)", loc="left", fontweight="bold")

    fig.savefig(FIG / "fig_noise_cv.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "fig_noise_cv.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / "fig_noise_cv.pdf")


if __name__ == "__main__":
    main()
