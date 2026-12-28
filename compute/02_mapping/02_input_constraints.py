"""Layer B: what the Luo et al. (2024) group means constrain.

The published table gives only group mean +/- SD (N=6 per group).  With a
normal model and an uninformative prior, the posterior for a group mean is
t_5(mean, SD/sqrt(6)).  We propagate that uncertainty through the ratios used
by the ECS-to-NVC mappings.  These intervals constrain the *inputs* to the
NVC model, not its outputs.  No NVC observation enters this script.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as tdist

from common import CSV_DIR
from ecs_data import GROUPS, ALPHA_REF, matched_folds

N = 6
DF = N - 1
RNG = np.random.default_rng(20261228)
NDRAW = 200_000


def alpha_bsum(a_pct):
    a = np.asarray(a_pct, dtype=float) / 100.0
    return (1.0 - a) / a


def draws(key_mean, key_sd, rng=RNG, ndraw=NDRAW):
    # posterior of the true group mean, not a predictive interval for a rat
    df = np.asarray(key_mean, dtype=float) + np.asarray(key_sd, dtype=float) / np.sqrt(N) * rng.standard_t(DF, size=ndraw)
    return df


def main():
    # --- group means, 95% posterior intervals (t_5) -------------------------
    rows = []
    for g, d in GROUPS.items():
        for var, sdkey in (("alpha", "alpha_sd"), ("lam", "lam_sd"), ("Dstar", "Dstar_sd"), ("T12", "T12_sd")):
            mean = float(d[var]); sd = float(d[sdkey])
            sem = sd / np.sqrt(N)
            half = tdist.ppf(0.975, DF) * sem
            rows.append({
                "group": g, "variable": var, "mean": mean, "sd": sd,
                "sem": sem, "ci_low": mean - half, "ci_high": mean + half,
                "n": N, "interval": "posterior 95% for group mean (t_5)",
            })
    gm = pd.DataFrame(rows)
    gm.to_csv(CSV_DIR / "layerB_group_means_ci.csv", index=False)

    # --- derived absolute quantities --------------------------------------
    absrows = []
    for g, d in GROUPS.items():
        a = draws(d["alpha"], d["alpha_sd"])
        lam = draws(d["lam"], d["lam_sd"])
        dstar = draws(d["Dstar"], d["Dstar_sd"])
        t12 = draws(d["T12"], d["T12_sd"])
        deriv = pd.DataFrame({
            "alpha": a,
            "volume_ratio_bsum": alpha_bsum(a),
            "Dstar": dstar,
            "Dstar_lam2": dstar * lam ** 2,
            "T12": t12,
            "k_clearance_per_min": np.log(2.0) / t12,
        })
        for col in deriv.columns:
            q = deriv[col].quantile([0.025, 0.5, 0.975])
            absrows.append({
                "group": g, "quantity": col, "median": q.loc[0.5],
                "ci_low": q.loc[0.025], "ci_high": q.loc[0.975],
                "n": N, "note": "derived from published mean +/- SD; t_5 posterior",
            })
    pd.DataFrame(absrows).to_csv(CSV_DIR / "layerB_absolute_scales_ci.csv", index=False)

    # --- matched input folds ----------------------------------------------
    # The alpha mapping uses the intracellular-to-ECS volume ratio.  The D*
    # mapping is the relative change in D*; the T1/2-to-clearance mapping uses
    # k_HU/k_CON = T12_CON/T12_HU.
    fold_rows = []
    for d in ("3", "7", "14"):
        hu = GROUPS[f"HU-{d}"]; con = GROUPS[f"CON-{d}"]
        a_h = draws(hu["alpha"], hu["alpha_sd"])
        a_c = draws(con["alpha"], con["alpha_sd"])
        ds_h = draws(hu["Dstar"], hu["Dstar_sd"])
        ds_c = draws(con["Dstar"], con["Dstar_sd"])
        t_h = draws(hu["T12"], hu["T12_sd"])
        t_c = draws(con["T12"], con["T12_sd"])
        fold_draws = {
            "alpha": alpha_bsum(a_h) / alpha_bsum(a_c),
            "Dstar": ds_h / ds_c,
            "T12_clearance": t_c / t_h,
        }
        for route, draw in fold_draws.items():
            qv = np.quantile(draw, [0.025, 0.5, 0.975])
            q = pd.Series(qv, index=[0.025, 0.5, 0.975])
            base = float(matched_folds(f"HU-{d}", f"CON-{d}")[{"alpha": "alpha", "Dstar": "Dstar", "T12_clearance": "T12"}[route]])
            # If the mapping is a power law fold^gamma, gamma in [0,2] spans
            # this range at this time.  This is an assumption range, not a CI.
            amb = np.array([base ** 0.0, base ** 2.0])
            fold_rows.append({
                "duration_d": int(d),
                "input": route,
                "matched_fold_identity": base,
                "median_mc": q.loc[0.5],
                "ci_low": q.loc[0.025],
                "ci_high": q.loc[0.975],
                "ci_contains_1": bool(q.loc[0.025] <= 1.0 <= q.loc[0.975]),
                "x_if_gamma_0": amb.min(),
                "x_if_gamma_2": amb.max(),
                "interval": "95% t_5 posterior for raw input fold",
                "note": "x_if_gamma range is mapping-assumption ambiguity, not a data CI",
            })
    pd.DataFrame(fold_rows).to_csv(CSV_DIR / "layerB_input_folds_ci.csv", index=False)

    # --- one compact input table for the report ----------------------------
    comp = []
    for row in fold_rows:
        comp.append(row)
    pd.DataFrame(comp).to_csv(CSV_DIR / "layerB_input_fold_summary.csv", index=False)
    print("layer B input constraints written")


if __name__ == "__main__":
    main()
