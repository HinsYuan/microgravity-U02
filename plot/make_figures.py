"""Recreate the U02 figures in English from the frozen U02 data tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True, parents=True)
ACTIVE_DATA = DATA


def use_data(name: str) -> None:
    """Select the per-figure data directory."""
    global ACTIVE_DATA
    ACTIVE_DATA = DATA / name

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11.5,
    "axes.titlesize": 12.5,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "figure.dpi": 160,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
COL = {"alpha": "#377eb8", "Dstar": "#e66101", "T12": "#1b9e77"}
LBL = {
    "alpha": r"$\alpha\to$ volume ratio",
    "Dstar": r"$D^*\to$ diffusion",
    "T12": r"$T_{1/2}\to$ clearance",
}
OUT_LABEL = {
    "D": "Basal diameter",
    "amp": r"$K^+$ evoked amplitude",
    "t": r"$K^+$ clearance recovery",
}
PARAM_COLORS = {"alpha": "#2a9d8f", "Dstar": "#2f6f9f", "T12half": "#d97706"}
NVC_COLORS = {"diameter": "#1d3557", "amplitude": "#6a4c93", "recovery": "#b5651d"}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(ACTIVE_DATA / name)


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: mapping fits, fit quality, and profile-likelihood identifiability
# ---------------------------------------------------------------------------
def fig1() -> None:
    use_data("fig1")
    pred = read("layerA_predictions.csv")
    pred = pred[(pred.model == "26-state") & (pred.fit_type == "free_gain_2p")]
    prof = read("identifiability_profile_cells.csv")
    prof = prof[prof.model == "26-state"]

    fig = plt.figure(figsize=(10.4, 8.8))
    gs = fig.add_gridspec(3, 2, width_ratios=[0.95, 1.18], height_ratios=[1, 1, 1],
                          hspace=0.38, wspace=0.30, left=0.075, right=0.975,
                          top=0.820, bottom=0.105)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    axh = fig.add_subplot(gs[0:3, 1])

    for ax, out in zip(axes, ("D", "amp", "t")):
        sub = pred[pred.output == out]
        ref = sub[sub.route == "T12"].sort_values("duration_d")
        ax.plot(ref.duration_d, ref.target_pct, color="#111111", lw=1.6,
                ls=(0, (4, 2)), marker="o", ms=5,
                label="26-state full reference", zorder=5)
        for route in ("alpha", "Dstar", "T12"):
            q = sub[sub.route == route].sort_values("duration_d")
            ax.fill_between(q.duration_d, q.band_low_pct, q.band_high_pct,
                            color=COL[route], alpha=0.14, lw=0, zorder=1)
            ax.plot(q.duration_d, q.fit_pct, color=COL[route], lw=1.7,
                    marker="s", ms=4, label=LBL[route], zorder=3)
        ax.axhline(0, color="#999999", lw=0.7, zorder=0)
        ax.set_xticks([3, 7, 14])
        ax.set_xlim(2.3, 14.7)
        ax.set_ylabel("Change vs control (%)", labelpad=4)
        tag = {"D": "(a1)", "amp": "(a2)", "t": "(a3)"}[out]
        ax.set_title(f"{tag}  {OUT_LABEL[out]}", loc="left", pad=6, fontweight="bold")
        vals = np.concatenate([q.band_low_pct.values for _, q in sub.groupby("route")] +
                              [q.band_high_pct.values for _, q in sub.groupby("route")] +
                              [ref.target_pct.values])
        lo, hi = float(vals.min()), float(vals.max())
        pad = max(1.0, 0.14 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
        ax.tick_params(length=3)
        if out == "t":
            ax.set_xlabel("Exposure duration (days)", labelpad=4)

    handles = [
        Line2D([0], [0], color="#111111", lw=1.6, ls=(0, (4, 2)), marker="o", ms=5,
               label="26-state full reference"),
        Line2D([0], [0], color=COL["alpha"], lw=1.7, marker="s", ms=4, label=LBL["alpha"]),
        Line2D([0], [0], color=COL["Dstar"], lw=1.7, marker="s", ms=4, label=LBL["Dstar"]),
        Line2D([0], [0], color=COL["T12"], lw=1.7, marker="s", ms=4, label=LBL["T12"]),
        Patch(facecolor="#888888", alpha=0.20, label=r"Luo input 95% CI"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.060, 0.982),
               ncol=5, frameon=False, handlelength=1.4, columnspacing=0.5, fontsize=8.8)

    scopes = ["D", "amp", "t", "all"]
    rows = [("alpha", "gamma", r"$\alpha$ exponent $\gamma_\alpha$"),
            ("alpha", "s", r"$\alpha$ scale $s_\alpha$"),
            ("Dstar", "gamma", r"$D^*$ exponent $\gamma_D$"),
            ("Dstar", "s", r"$D^*$ scale $s_D$"),
            ("T12", "gamma", r"$T_{1/2}$ exponent $\gamma_T$"),
            ("T12", "s", r"$T_{1/2}$ clearance scale $s_T$")]
    M = np.zeros((len(rows), len(scopes)))
    rejected = np.zeros_like(M, dtype=bool)
    for i, (route, param, _) in enumerate(rows):
        for j, scope in enumerate(scopes):
            q = prof[(prof.route == route) & (prof.param == param) & (prof.scope == scope)].iloc[0]
            M[i, j] = q.strength
            rejected[i, j] = bool(q.fit_rejected)
    cmap = plt.get_cmap("viridis")
    rgb = np.empty((len(rows), len(scopes), 3))
    for i in range(len(rows)):
        for j in range(len(scopes)):
            rgb[i, j] = (0.86, 0.86, 0.86) if rejected[i, j] else cmap(M[i, j])[:3]
    axh.imshow(rgb, aspect="auto", interpolation="nearest")
    for i in range(len(rows)):
        for j in range(len(scopes)):
            text = "x" if rejected[i, j] else f"{M[i, j]:.2f}"
            axh.text(j, i, text, ha="center", va="center", fontsize=11.0,
                     color="#444444" if rejected[i, j] else "white")
            if rejected[i, j]:
                axh.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                        hatch="////", edgecolor="#666666", lw=0.0, alpha=0.7))
    axh.set_xticks(range(len(scopes)))
    axh.set_xticklabels(["Basal\ndiameter", "K$^+$\namplitude", "K$^+$\nrecovery", "Joint"], fontsize=10.0)
    axh.set_yticks(range(len(rows)))
    axh.set_yticklabels([r[2] for r in rows], fontsize=10.5)
    axh.set_title("(b)  Parameter identifiability (profile likelihood)\n"
                  "x / hatching: simplified mapping cannot reconstruct the reference (rejected)",
                  loc="left", pad=8, fontweight="bold", fontsize=12.0)
    axh.tick_params(length=0)
    for yline in (1.5, 3.5):
        axh.axhline(yline, color="white", lw=1.5)
    sm = ScalarMappable(norm=Normalize(0, 1), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axh, fraction=0.035, pad=0.02)
    cb.set_label("Identifiability strength = 1 - CI width / prior width", fontsize=9.5)
    cb.ax.tick_params(labelsize=9.0)

    fig.text(0.055, 0.010,
             "Fits use two free parameters per mapping (n=9 model-internal outputs); bands are the Luo input 95% CI. "
             "Reference: 26-state model output, not an NVC observation. Fit metrics are in Table 2.",
             ha="left", va="bottom", fontsize=9.2, color="#555555")
    save(fig, "fig1_mapping_identifiability")


# ---------------------------------------------------------------------------
# Figure 2: B/C time-dependent ECS trajectories and 26-state NVC outputs
# ---------------------------------------------------------------------------
def fig2() -> None:
    use_data("fig2")
    traj = read("trajectories_exposure.csv")
    nvc = read("nvc_exposure26.csv")
    anchors = read("ecs_anchor_folds.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.2))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.30, wspace=0.24)

    ax = axes[0]
    ax.axvspan(14, 30, color="#d9d9d9", alpha=0.28, lw=0, zorder=0)
    ax.axvline(14, color="black", lw=0.7, ls=":")
    for name in ("alpha", "Dstar", "T12half"):
        b = traj[(traj.version == "B_primary") & (traj.day <= 30)].sort_values("day")
        cc = traj[(traj.version == "C_primary") & (traj.day <= 30)].sort_values("day")
        ax.plot(b.day, b[name], color=PARAM_COLORS[name], lw=1.2, ls="-", zorder=4)
        ax.plot(cc.day, cc[name], color=PARAM_COLORS[name], lw=1.0, ls=(0, (4, 2)), zorder=4)
    for name, col in (("alpha_fold", "alpha"), ("Dstar_fold", "Dstar"), ("T12half_fold", "T12half")):
        ax.scatter(anchors.time_d, anchors[name], s=18, facecolor="white",
                   edgecolor=PARAM_COLORS[col], linewidth=0.8, zorder=6)
    ax.set_xlim(-0.5, 30)
    ax.set_ylim(0.90, 1.21)
    ax.set_xticks([0, 3, 7, 14, 30])
    ax.set_xlabel("Exposure duration (days)")
    ax.set_ylabel("Fold relative to time-matched control")
    ax.set_title("(a)  ECS parameters: B data-anchored vs C loading prior", loc="left", fontsize=10.3)
    ax.text(15.0, 1.19, "14-30 d: no direct ECS anchor", fontsize=6.4, color="#444")
    handles = [
        Line2D([0], [0], color=PARAM_COLORS["alpha"], lw=1.2, label=r"$\alpha$ (volume ratio)"),
        Line2D([0], [0], color=PARAM_COLORS["Dstar"], lw=1.2, label=r"$D^*$"),
        Line2D([0], [0], color=PARAM_COLORS["T12half"], lw=1.2, label=r"$T_{1/2}$"),
        Line2D([0], [0], color="black", lw=1.1, label="B: data-anchored"),
        Line2D([0], [0], color="black", lw=1.0, ls=(0, (4, 2)), label="C: loading prior"),
    ]
    ax.legend(handles=handles, ncol=3, loc="upper left", bbox_to_anchor=(0.0, -0.28),
              frameon=False, handlelength=1.5, columnspacing=0.8, borderaxespad=0.0)

    ax = axes[1]
    ax.axvspan(14, 30, color="#d9d9d9", alpha=0.28, lw=0, zorder=0)
    ax.axvline(14, color="black", lw=0.7, ls=":")
    ax.axhline(0, color="black", lw=0.45, alpha=0.5)
    for col, color, label in (
        ("diameter_pct", NVC_COLORS["diameter"], "Basal diameter"),
        ("amplitude_pct", NVC_COLORS["amplitude"], r"$K^+$ evoked amplitude"),
        ("kp_recovery_pct", NVC_COLORS["recovery"], r"$K^+$ clearance recovery"),
    ):
        b = nvc[(nvc.version == "B_primary") & (nvc.day <= 30)].sort_values("day")
        cc = nvc[(nvc.version == "C_primary") & (nvc.day <= 30)].sort_values("day")
        ax.plot(b.day, b[col], color=color, lw=1.2, ls="-", zorder=4)
        ax.plot(cc.day, cc[col], color=color, lw=1.0, ls=(0, (4, 2)), zorder=4)
    ax.set_xlim(-0.5, 30)
    ax.set_ylim(-45, 30)
    ax.set_xticks([0, 3, 7, 14, 30])
    ax.set_xlabel("Exposure duration (days)")
    ax.set_ylabel("Change from control (%)")
    ax.set_title(r"(b)  NVC output (26-state SMC-Kir; $T_{1/2}\to R_{\rm dc}$)", loc="left", fontsize=10.3)
    handles = [
        Line2D([0], [0], color=NVC_COLORS["diameter"], lw=1.2, label="Basal diameter"),
        Line2D([0], [0], color=NVC_COLORS["amplitude"], lw=1.2, label=r"$K^+$ evoked amplitude"),
        Line2D([0], [0], color=NVC_COLORS["recovery"], lw=1.2, label=r"$K^+$ clearance recovery"),
        Line2D([0], [0], color="black", lw=1.1, label="B: time-dependent"),
        Line2D([0], [0], color="black", lw=1.0, ls=(0, (4, 2)), label="C: time-dependent (loading prior)"),
    ]
    ax.legend(handles=handles, ncol=3, loc="upper left", bbox_to_anchor=(0.0, -0.28),
              frameon=False, handlelength=1.5, columnspacing=0.8, borderaxespad=0.0)

    fig.text(0.5, 0.015,
             "B: anchors at 3/7/14 d, linear interpolation, last-observation carried forward after 14 d. "
             "C: two-timescale loading prior fitted with 1.95/5.76 d (3.15 d intermediate sensitivity).\n"
             "Shaded 14-30 d: no direct ECS anchor. Values after 14 d are scenario extrapolations, not predictions.",
             ha="center", va="bottom", fontsize=6.4, color="#333", linespacing=1.4)
    save(fig, "fig2_time_dependent")


# ---------------------------------------------------------------------------
# Figure 3: B, C, A, and S14 comparison
# ---------------------------------------------------------------------------
def fig3() -> None:
    use_data("fig3")
    nvc = read("nvc_exposure26.csv")
    mv = read("nvc_model_versions.csv")
    traj = read("trajectories_exposure.csv")
    anchors = read("ecs_anchor_folds.csv")

    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.1), sharex="row")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.17, hspace=0.38, wspace=0.30)
    top = ["alpha", "Dstar", "T12half"]
    titles = {"alpha": r"$\alpha$ (volume ratio)", "Dstar": r"$D^*$ (diffusion)", "T12half": r"$T_{1/2}$ (half-life)"}
    for j, name in enumerate(top):
        ax = axes[0, j]
        b = traj[(traj.version == "B_primary") & (traj.day <= 30)].sort_values("day")
        cc = traj[(traj.version == "C_primary") & (traj.day <= 30)].sort_values("day")
        aa = traj[(traj.version == "A_primary") & (traj.day <= 30)].sort_values("day")
        ax.plot(b.day, b[name], color=PARAM_COLORS[name], lw=1.15, ls="-")
        ax.plot(cc.day, cc[name], color=PARAM_COLORS[name], lw=1.0, ls=(0, (4, 2)))
        ax.plot(aa.day, aa[name], color=PARAM_COLORS[name], lw=0.9, ls=(0, (1.5, 2)))
        ax.scatter(anchors.time_d, anchors[f"{name}_fold"], s=14, facecolor="white",
                   edgecolor=PARAM_COLORS[name], linewidth=0.8, zorder=5)
        ax.axvline(14, color="#777777", lw=0.6, ls=":")
        ax.set_title(titles[name], fontsize=9.0)
        ax.set_ylabel("Fold")
        ax.set_xticks([0, 3, 7, 14, 30])
        ax.set_xlim(-0.5, 30)
    bottom = [("diameter_pct", "Basal diameter"), ("amplitude_pct", r"$K^+$ evoked amplitude"),
              ("kp_recovery_pct", r"$K^+$ clearance recovery")]
    for j, (metric, label) in enumerate(bottom):
        ax = axes[1, j]
        for version, style, color, width, lab in (
            ("B_primary", "-", NVC_COLORS["diameter" if j == 0 else "amplitude" if j == 1 else "recovery"], 1.15, "B"),
            ("C_primary", (0, (4, 2)), NVC_COLORS["diameter" if j == 0 else "amplitude" if j == 1 else "recovery"], 1.0, "C"),
            ("A_primary", (0, (1.5, 2)), "#777777", 0.9, "A (counterexample)"),
            ("S14", (0, (4, 2)), "#444444", 0.9, "S14"),
        ):
            sub = nvc[(nvc.version == version) & (nvc.day.isin([3, 7, 14, 30]))].sort_values("day")
            if version in ("A_primary", "S14"):
                sub = mv[(mv.model == "SMC26") & (mv.version == version) &
                         (mv.day.isin([3, 7, 14, 30]))].sort_values("day")
            ax.plot(sub.day, sub[metric], color=color, lw=width, ls=style,
                    marker="o", ms=2.2, label=lab)
        ax.axhline(0, color="black", lw=0.45, alpha=0.5)
        ax.set_title(label, fontsize=9.0)
        if j == 0:
            ax.set_ylabel("Change from control (%)")
            ax.legend(loc="lower right", fontsize=5.8, frameon=False)
        ax.set_xticks([3, 7, 14, 30])
        ax.set_xlabel("Exposure duration (days)")
    for ax in axes[0, :]:
        ax.set_xlabel("Exposure duration (days)")

    fig.text(0.5, 0.018,
             "A uses recovery constants 5.13/12.98 d as loading times (counterexample); "
             "S14 applies the 14 d state from t=0. B/C values after 14 d are extrapolations; "
             "no ECS anchor exists after 14 d.",
             ha="center", fontsize=6.2, color="#333")
    save(fig, "fig3_B_C_step")


# ---------------------------------------------------------------------------
# Figure 4: sensitivity analyses
# ---------------------------------------------------------------------------
def fig4() -> None:
    use_data("fig4")
    cv = read("nvc_c_variants26.csv")
    mp = read("nvc_mapping26.csv")
    rec = read("nvc_recovery26.csv")
    ctrl = read("nvc_control.csv").query("model == 'SMC26'").iloc[0]
    mv = read("nvc_model_versions.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.2))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.94, bottom=0.10, hspace=0.40, wspace=0.27)

    ax = axes[0, 0]
    variants = ["C_primary", "C_fastmid", "C_midslow", "C_common_tau", "C_uniform315", "C_positive"]
    labels = {"C_primary": "C 1.95/5.76", "C_fastmid": "C 1.95/3.15",
              "C_midslow": "C 3.15/5.76", "C_common_tau": r"C common $\tau$=4.72",
              "C_uniform315": r"C single $\tau$=3.15", "C_positive": "C nonnegative"}
    colors = {"C_primary": "#1d3557", "C_fastmid": "#6a4c93", "C_midslow": "#b5651d",
              "C_common_tau": "#2a9d8f", "C_uniform315": "#8d99ae", "C_positive": "#999999"}
    for v in variants:
        sub = cv[(cv.version == v) & (cv.model == "SMC26")].sort_values("day")
        ax.plot(sub.day, sub["diameter_pct"], marker="o", ms=2.0, lw=1.0,
                color=colors[v], label=labels[v])
    piv = cv[cv.model == "SMC26"].pivot_table(index="day", columns="version", values="diameter_pct")
    ax.fill_between(piv.index, piv.min(axis=1), piv.max(axis=1), color="#cccccc", alpha=0.35, lw=0)
    ax.axhline(0, color="black", lw=0.45, alpha=0.5)
    ax.set_xlim(2.5, 31)
    ax.set_xticks([3, 7, 14, 30])
    ax.set_title("(a)  C: loading-time allocation, 3.15 d intermediate, single tau", loc="left", fontsize=9.0)
    ax.set_xlabel("Exposure duration (days)")
    ax.set_ylabel("Basal diameter vs control (%)")
    ax.legend(loc="best", fontsize=5.4, frameon=False, ncol=2)

    ax = axes[0, 1]
    for m, color, lab in (("rdc", "#1d3557", r"$T_{1/2}\to R_{\rm dc}$"), ("both", "#b5651d", "Both"),
                          ("diffusion", "#2a9d8f", "Diffusion term"), ("none", "#8d99ae", "No T1/2 mapping")):
        sub = mp[(mp.version == "B_primary") & (mp.mapping == m)].sort_values("day")
        ax.plot(sub.day, sub["diameter_pct"], marker="o", ms=2.0, lw=1.0, color=color, label=lab)
    ax.axhline(0, color="black", lw=0.45, alpha=0.5)
    ax.set_xlim(2.5, 31)
    ax.set_xticks([3, 7, 14, 30])
    ax.set_title(r"(b)  B: sensitivity of the $T_{1/2}$ mapping", loc="left", fontsize=9.0)
    ax.set_xlabel("Exposure duration (days)")
    ax.set_ylabel("Basal diameter vs control (%)")
    ax.legend(loc="best", fontsize=5.4, frameon=False)

    ax = axes[1, 0]
    for tau, color in zip([5.13, 5.76, 12.98, 38.63], ("#1d3557", "#2a9d8f", "#b5651d", "#8d99ae")):
        sub = rec[(rec.version == "B_primary") & (np.isclose(rec.tau, tau))].sort_values("day_after_return")
        base = sub[sub.day_after_return == 0]["diameter_um"].iloc[0] - ctrl["diameter"]
        vals = (sub["diameter_um"].to_numpy() - ctrl["diameter"]) / base
        ax.plot(sub.day_after_return, vals, lw=1.0, color=color, label=rf"$\tau$={tau:g} d")
    ax.axvline(21, color="#777777", lw=0.6, ls="--")
    ax.axhline(0, color="black", lw=0.45, alpha=0.5)
    ax.set_xlim(0, 60)
    ax.set_ylim(-0.02, 1.06)
    ax.set_title("(c)  B: recovery-time prior (remaining basal-diameter deviation)", loc="left", fontsize=9.0)
    ax.set_xlabel("Days after return")
    ax.set_ylabel("Remaining deviation / day-30 deviation")
    ax.legend(loc="upper right", fontsize=5.4, frameon=False)

    ax = axes[1, 1]
    for model, color, lab in (("SMC26", "#1d3557", "26-state SMC-Kir (primary)"),
                              ("EC27", "#b5651d", "27-state EC-SMC (sensitivity)")):
        sub = mv[(mv.model == model) & (mv.version == "B_primary") &
                 (mv.day.isin([3, 7, 14, 30]))].sort_values("day")
        ax.plot(sub.day, sub["diameter_pct"], marker="o", ms=2.0, lw=1.0, color=color, label=lab)
    ax.axhline(0, color="black", lw=0.45, alpha=0.5)
    ax.set_xlim(2.5, 31)
    ax.set_xticks([3, 7, 14, 30])
    ax.set_title("(d)  Model version: 26-state vs 27-state", loc="left", fontsize=9.0)
    ax.set_xlabel("Exposure duration (days)")
    ax.set_ylabel("Basal diameter vs control (%)")
    ax.legend(loc="best", fontsize=5.4, frameon=False)
    save(fig, "fig4_sensitivity")


# ---------------------------------------------------------------------------
# Supplementary Figure S1: output equivalence and Sobol sensitivity
# ---------------------------------------------------------------------------
def figS1() -> None:
    use_data("figS1")
    eq = read("output_equivalence.csv")
    eq = eq[eq.model == "26-state"].copy()
    sobol = read("sobol_mapping_parameters_26_7d.csv")

    def label_pair(row) -> str:
        a = {"Dstar": r"$D^*$", "T12": r"$T_{1/2}$", "alpha": r"$\alpha$"}.get(row.route_a, row.route_a)
        b = {"Dstar": r"$D^*$", "T12": r"$T_{1/2}$", "alpha": r"$\alpha$",
             "full_reference": "full reference"}.get(row.route_b, row.route_b)
        return f"{a} vs {b}"

    eq["label"] = eq.apply(label_pair, axis=1)
    eq = eq.sort_values("max_abs_diff_pct")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), gridspec_kw={"width_ratios": [1.0, 1.1]})
    fig.subplots_adjust(left=0.19, right=0.97, top=0.86, bottom=0.18, wspace=0.35)

    ax = axes[0]
    y = np.arange(len(eq))
    ax.barh(y, eq.max_abs_diff_pct, color="#4c72b0", alpha=0.85, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(eq.label, fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 60)
    ax.set_xlabel("Maximum absolute difference across 9 outputs (percentage points)")
    ax.set_title("(a)  Output equivalence (26-state, identity folds)", loc="left", fontsize=10.0)
    ax.axvline(1.96, color="#777777", ls=":", lw=1.0)
    ax.axvline(9.8, color="#777777", ls="--", lw=1.0)
    for yi, v in zip(y, eq.max_abs_diff_pct):
        ax.text(v * 1.08, yi, f"{v:.2f}", va="center", fontsize=7.2)
    ax.tick_params(length=2)

    ax = axes[1]
    rows = [("gamma", "gamma_alpha", r"$\gamma_\alpha$"), ("gamma", "gamma_Dstar", r"$\gamma_D$"),
            ("gamma", "gamma_T12", r"$\gamma_T$"), ("scale", "s_alpha", r"$s_\alpha$"),
            ("scale", "s_Dstar", r"$s_D$"), ("scale", "s_T12", r"$s_T$")]
    cols = ["K_P", "D", "amp", "t"]
    M = np.zeros((len(rows), len(cols)))
    for i, (par, name, _) in enumerate(rows):
        for j, out in enumerate(cols):
            M[i, j] = float(sobol[(sobol.parameterization == par) &
                                  (sobol.output == out) & (sobol.parameter == name)]
                            .iloc[0]["ST"])
    im = ax.imshow(np.clip(M, 0, 1), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] < 0.65 else "black", fontsize=8.0)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["Basal\nK$_P$", "Basal\ndiameter", "K$^+$\namplitude", "K$^+$\nrecovery"], fontsize=7.6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows], fontsize=9.0)
    ax.set_title(r"(b)  Sobol total effect ST (26-state, 7 d)", loc="left", fontsize=10.0)
    ax.axhline(2.5, color="white", lw=1.5)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Total effect ST", fontsize=8.5)
    fig.text(0.065, 0.025,
             "Output equivalence uses the three identity folds and 26-state model outputs; vertical lines are 1.96 and 9.8 percentage points "
             "(1% and 5% noise thresholds).\nSobol indices use Saltelli sampling (N=32) over analysis priors gamma in [0,2], s in [0.9,1.1]. "
             "ST values above 1 are finite-sample artefacts; relative magnitudes are interpreted.",
             fontsize=7.6, color="#333")
    save(fig, "figS1_mapping_full")


def main() -> None:
    fig1()
    fig2()
    fig3()
    fig4()
    figS1()
    print("Wrote English figures to", FIG)


if __name__ == "__main__":
    main()
