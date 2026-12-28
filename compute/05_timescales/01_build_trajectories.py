#!/usr/bin/env python3
"""Stage 1: anchors, A/B trajectories, A variants, Monte-Carlo anchor draws."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import common as c


def write_provenance():
    rows = [
        {
            "endpoint": "global perfusion",
            "tau_recovery_d": 5.12973413706503,
            "fit_definition": "group-mean first-order loading during HDT (separate rise) + independent first-order recovery after HDT end",
            "sample": "Tidwell et al. 2023, n=11, 30 d -6 deg HDT + 0.5% CO2; baseline/HDT7/HDT29/R+5/R+12 group means",
            "uncertainty": "84 joint covariance settings: 4.3-6.3 d; 40 marginal SD perturbations: 4.9-5.3 d",
            "caveat": "group-mean descriptive constant; not an individual rate and not an ECS measurement",
            "source": "microgravity1_RE/src/run_recovery_extension.py; research_revision_2026-09-29/outputs/extension_partitions.csv",
        },
        {
            "endpoint": "ventricular volume",
            "tau_recovery_d": 5.7612907108963025,
            "fit_definition": "same independent first-order recovery model",
            "sample": "Tidwell et al. 2023, n=11, group means",
            "uncertainty": "84 joint covariance settings: 3.3-6.5 d; 40 marginal SD perturbations: 4.4-6.5 d",
            "caveat": "group-mean descriptive constant; not an individual rate and not an ECS measurement",
            "source": "microgravity1_RE/src/run_recovery_extension.py",
        },
        {
            "endpoint": "PVS volume",
            "tau_recovery_d": 12.981679792308693,
            "fit_definition": "same independent first-order recovery model",
            "sample": "Tidwell et al. 2023, n=11, group means",
            "uncertainty": "84 joint covariance settings: 9.0-13.0 d; 40 marginal SD perturbations: 10.6-16.4 d; recovery-window displacement f in [-0.4,0.4], three shapes: 5.69-38.63 d",
            "caveat": "the 5.69-38.63 d interval is a conditional sensitivity envelope, not a confidence interval; endpoint ordering (PVS slowest) is more robust than the absolute constant",
            "source": "microgravity1_RE/research_revision_2026-10-29/outputs/recovery_confound_summary.json",
        },
    ]
    pd.DataFrame(rows).to_csv(c.RESULTS / "recovery_constants_provenance.csv", index=False)

    # Separate loading times from the same fits, recorded only to prevent confusion.
    note = pd.DataFrame([
        {"quantity": "HDT loading time constants (perfusion/ventricle/PVS)",
         "value_d": "1.95 / 5.76 / 3.15",
         "use_in_this_demo": "NOT used",
         "note": "these are separate first-order rise constants from the same joint fit; 5.13/5.76/12.98 are recovery constants"},
        {"quantity": "reported recovery constants (perfusion/ventricle/PVS)",
         "value_d": "5.13 / 5.76 / 12.98",
         "use_in_this_demo": "recovery time-scale priors only",
         "note": "never treated as ECS exposure loading constants or individual constants"},
    ])
    note.to_csv(c.RESULTS / "recovery_constant_roles.csv", index=False)


def write_anchor_table():
    rows = []
    for d in c.ANCHOR_TIMES:
        r = {"time_d": int(d)}
        for j, name in enumerate(c.PARAM_NAMES):
            v = c.ANCHORS[name][int(d)]
            r[f"{name}_fold"] = v
        r["T12_clearance_fold"] = 1.0 / c.ANCHORS["T12half"][int(d)]
        rows.append(r)
    df = pd.DataFrame(rows)
    # Interpolate is not the MC band; bands are added after the draws.
    df.to_csv(c.RESULTS / "ecs_anchor_folds.csv", index=False)


def write_a_fits():
    rows = []
    for variant, spec in c.A_VARIANTS.items():
        fit = c.fit_A_variant(c.ANCHOR_ARRAY, variant)
        for j, name in enumerate(c.PARAM_NAMES):
            if fit["kind"] == "two":
                coefs = [fit["coefs"][j, 0], fit["coefs"][j, 1]]
                taus = list(fit["taus"])
                coef_common = np.nan
                tau_common = np.nan
            elif fit["kind"] == "single":
                coefs = [fit["coefs"][j]]
                taus = [fit["taus"][0]]
                coef_common = np.nan
                tau_common = np.nan
            elif fit["kind"] == "assigned":
                coefs = [fit["coefs"][j]]
                taus = [fit["taus"][j]]
                coef_common = np.nan
                tau_common = np.nan
            else:
                coefs = [fit["coefs"][j]]
                taus = []
                coef_common = fit["coefs"][j]
                tau_common = fit["tau_common"]
            # In-sample RMSE at the three anchors.
            if fit["kind"] == "two":
                pred = c.two_exp_at(c.ANCHOR_TIMES, fit["coefs"], fit["taus"])[:, j]
            elif fit["kind"] == "single":
                pred = c.single_exp_at(c.ANCHOR_TIMES, fit["coefs"], fit["taus"][0])[:, j]
            elif fit["kind"] == "assigned":
                pred = 1.0 + fit["coefs"][j] * (1.0 - np.exp(-c.ANCHOR_TIMES / fit["taus"][j]))
            else:
                pred = c.single_exp_at(c.ANCHOR_TIMES, fit["coefs"], fit["tau_common"])[:, j]
            rmse = float(np.sqrt(np.mean((pred - c.ANCHOR_ARRAY[:, j]) ** 2)))
            fold180 = float(np.asarray(c.A_fold_at(180, fit)).ravel()[j])
            fold365 = float(np.asarray(c.A_fold_at(365, fit)).ravel()[j])
            rows.append({
                "variant": variant,
                "kind": fit["kind"],
                "parameter": name,
                "coef_1": coefs[0] if len(coefs) > 0 else np.nan,
                "coef_2": coefs[1] if len(coefs) > 1 else np.nan,
                "coef_3": np.nan,
                "tau_1": taus[0] if len(taus) > 0 else np.nan,
                "tau_2": taus[1] if len(taus) > 1 else np.nan,
                "tau_common": tau_common,
                "coef_common": coef_common,
                "rmse_anchor": rmse,
                "fold_180": fold180,
                "fold_365": fold365,
            })
    pd.DataFrame(rows).to_csv(c.RESULTS / "a_fits.csv", index=False)

    # Fast/slow label swap is an exact algebraic invariance when both amplitudes
    # are free.  Quantify it instead of presenting it as an independent conclusion.
    swap_rows = []
    for variant in ("A_primary",):
        f2 = c.fit_A_variant(c.ANCHOR_ARRAY, "A_swap")
        fa = c.fit_A_variant(c.ANCHOR_ARRAY, variant)
        dif = c.max_abs_fold_difference_at(np.linspace(0, 365, 3651),
                                           fa["coefs"], fa["taus"],
                                           f2["coefs"], f2["taus"])
        swap_rows.append({"variant_a": "A_primary", "variant_b": "A_swap",
                          "max_abs_fold_difference_0_365": dif,
                          "interpretation": "free amplitudes: swapping 5.13 and 12.98 only swaps A_f and A_s; trajectory identical"})
    pd.DataFrame(swap_rows).to_csv(c.RESULTS / "a_swap_equivalence.csv", index=False)

    # Three-term exact fit with 5.76 as a third fixed component.
    taus = (5.13, 5.76, 12.98)
    X = np.column_stack([1.0 - np.exp(-c.ANCHOR_TIMES / t) for t in taus])
    cond = float(np.linalg.cond(X))
    coefs = c.fit_three_term_exact(c.ANCHOR_ARRAY, taus)
    rows = []
    for j, name in enumerate(c.PARAM_NAMES):
        plateau = 1.0 + float(np.sum(coefs[j]))
        rows.append({
            "parameter": name, "coef_5.13": coefs[j, 0],
            "coef_5.76": coefs[j, 1], "coef_12.98": coefs[j, 2],
            "design_condition_number": cond,
            "fold_30": 1.0 + float(np.sum(coefs[j] * (1 - np.exp(-30 / np.array(taus))))),
            "fold_180": 1.0 + float(np.sum(coefs[j] * (1 - np.exp(-180 / np.array(taus))))),
            "plateau_365": plateau,
        })
    pd.DataFrame(rows).to_csv(c.RESULTS / "a_three_term_diagnostic.csv", index=False)

    # Crossing times of A_primary back through 1.
    fit = c.fit_A_variant(c.ANCHOR_ARRAY, "A_primary")
    crossings = []
    for j, name in enumerate(c.PARAM_NAMES):
        f = lambda t: float(c.A_fold_at(t, fit)[j] - 1.0)
        roots = []
        grid = np.linspace(0, 365, 3651)
        vals = np.array([f(x) for x in grid])
        for a, b, va, vb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
            if va * vb < 0:
                roots.append(float(brentq(f, a, b)))
        crossings.append({"parameter": name, "root_days": ";".join(f"{r:.1f}" for r in roots)})
    pd.DataFrame(crossings).to_csv(c.RESULTS / "a_primary_crossings.csv", index=False)


def write_c_fits():
    rows = []
    for variant, spec in c.C_VARIANTS.items():
        fit = c.fit_C_variant(c.ANCHOR_ARRAY, variant)
        for j, name in enumerate(c.PARAM_NAMES):
            if fit["kind"] == "two":
                coefs = [fit["coefs"][j, 0], fit["coefs"][j, 1]]
                taus = list(fit["taus"])
                coef_common = np.nan
                tau_common = np.nan
            elif fit["kind"] == "single":
                coefs = [fit["coefs"][j]]
                taus = [fit["taus"][0]]
                coef_common = np.nan
                tau_common = np.nan
            else:
                coefs = [fit["coefs"][j]]
                taus = []
                coef_common = fit["coefs"][j]
                tau_common = fit["tau_common"]
            if fit["kind"] == "two":
                pred = c.two_exp_at(c.ANCHOR_TIMES, fit["coefs"], fit["taus"])[:, j]
            elif fit["kind"] == "single":
                pred = c.single_exp_at(c.ANCHOR_TIMES, fit["coefs"], fit["taus"][0])[:, j]
            else:
                pred = c.single_exp_at(c.ANCHOR_TIMES, fit["coefs"], fit["tau_common"])[:, j]
            rows.append({
                "variant": variant, "kind": fit["kind"], "parameter": name,
                "coef_1": coefs[0] if len(coefs) > 0 else np.nan,
                "coef_2": coefs[1] if len(coefs) > 1 else np.nan,
                "coef_3": np.nan,
                "tau_1": taus[0] if len(taus) > 0 else np.nan,
                "tau_2": taus[1] if len(taus) > 1 else np.nan,
                "tau_common": tau_common,
                "coef_common": coef_common,
                "rmse_anchor": float(np.sqrt(np.mean((pred - c.ANCHOR_ARRAY[:, j]) ** 2))),
                "fold_180": float(np.asarray(c.C_fold_at(180, fit)).ravel()[j]),
                "fold_365": float(np.asarray(c.C_fold_at(365, fit)).ravel()[j]),
            })
    pd.DataFrame(rows).to_csv(c.RESULTS / "c_fits.csv", index=False)

    fa = c.fit_C_variant(c.ANCHOR_ARRAY, "C_primary")
    fb = c.fit_C_variant(c.ANCHOR_ARRAY, "C_swap")
    dif = c.max_abs_fold_difference_at(np.linspace(0, 365, 3651),
                                       fa["coefs"], fa["taus"],
                                       fb["coefs"], fb["taus"])
    pd.DataFrame([{"variant_a": "C_primary", "variant_b": "C_swap",
                   "max_abs_fold_difference_0_365": dif,
                   "interpretation": "free amplitudes: swapping 1.95 and 5.76 only swaps coefficients"}]).to_csv(
        c.RESULTS / "c_swap_equivalence.csv", index=False)

    taus = (1.95, 3.15, 5.76)
    X = np.column_stack([1.0 - np.exp(-c.ANCHOR_TIMES / t) for t in taus])
    cond = float(np.linalg.cond(X))
    coefs = c.fit_three_term_exact(c.ANCHOR_ARRAY, taus)
    rows = []
    for j, name in enumerate(c.PARAM_NAMES):
        rows.append({
            "parameter": name, "coef_1.95": coefs[j, 0],
            "coef_3.15": coefs[j, 1], "coef_5.76": coefs[j, 2],
            "design_condition_number": cond,
            "fold_30": 1.0 + float(np.sum(coefs[j] * (1 - np.exp(-30 / np.array(taus))))),
            "fold_180": 1.0 + float(np.sum(coefs[j] * (1 - np.exp(-180 / np.array(taus))))),
            "plateau_365": 1.0 + float(np.sum(coefs[j])),
        })
    pd.DataFrame(rows).to_csv(c.RESULTS / "c_three_term_diagnostic.csv", index=False)

    crossings = []
    for j, name in enumerate(c.PARAM_NAMES):
        f = lambda t: float(np.asarray(c.C_fold_at(t, fa)).ravel()[j] - 1.0)
        roots = []
        grid = np.linspace(0, 365, 3651)
        vals = np.array([f(x) for x in grid])
        for a, b, va, vb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
            if va * vb < 0:
                roots.append(float(brentq(f, a, b)))
        crossings.append({"parameter": name, "root_days": ";".join(f"{r:.1f}" for r in roots)})
    pd.DataFrame(crossings).to_csv(c.RESULTS / "c_primary_crossings.csv", index=False)


def write_trajectories():
    # Exposure trajectories.
    rows = []
    for day in c.EXPOSURE_DAYS:
        b = c.B_fold_at(day)
        rows.append({"day": day, "version": "B_primary", **dict(zip(c.PARAM_NAMES, b))})
        for v in c.A_VARIANTS:
            fit = c.fit_A_variant(c.ANCHOR_ARRAY, v)
            a = c.A_fold_at(day, fit)
            rows.append({"day": day, "version": v, **dict(zip(c.PARAM_NAMES, a))})
        for v in c.C_VARIANTS:
            fit = c.fit_C_variant(c.ANCHOR_ARRAY, v)
            a = c.C_fold_at(day, fit)
            rows.append({"day": day, "version": v, **dict(zip(c.PARAM_NAMES, a))})
        for step_day in (3, 7, 14):
            s = c.step_fold_at(day, anchor_day=step_day)
            rows.append({"day": day, "version": f"S{step_day}", **dict(zip(c.PARAM_NAMES, s))})
    pd.DataFrame(rows).to_csv(c.RESULTS / "trajectories_exposure.csv", index=False)

    # Recovery trajectories.  Primary recovery begins at day 30 (the HDBR
    # protocol that produced the recovery constants); a day-14 start is kept
    # as a sensitivity because 14 d is the last ECS anchor.
    b30 = c.B_fold_at(30)
    a30 = c.A_fold_at(30, c.fit_A_variant(c.ANCHOR_ARRAY, "A_primary"))
    b14 = c.B_fold_at(14)
    a14 = c.A_fold_at(14, c.fit_A_variant(c.ANCHOR_ARRAY, "A_primary"))
    rows = []
    for version, end30, end14 in (("B_primary", b30, b14), ("A_primary", a30, a14)):
        for tau in c.RECOVERY_TAUS:
            for r in c.RECOVERY_DAYS:
                f = c.recovery_fold_at(r, end30, tau)
                rows.append({"version": version, "tau": tau, "recovery_start_d": 30,
                             "days_after_return": r, "full_day": 30 + r,
                             **dict(zip(c.PARAM_NAMES, f))})
        for r in c.RECOVERY_DAYS:
            f = c.recovery_fold_at(r, end14, 12.98)
            rows.append({"version": version, "tau": 12.98, "recovery_start_d": 14,
                         "days_after_return": r, "full_day": 14 + r,
                         **dict(zip(c.PARAM_NAMES, f))})
    c30 = c.C_fold_at(30, c.fit_C_variant(c.ANCHOR_ARRAY, "C_primary"))
    for tau in c.RECOVERY_TAUS:
        for r in c.RECOVERY_DAYS:
            f = c.recovery_fold_at(r, c30, tau)
            rows.append({"version": "C_primary", "tau": tau, "recovery_start_d": 30,
                         "days_after_return": r, "full_day": 30 + r,
                         **dict(zip(c.PARAM_NAMES, f))})
    pd.DataFrame(rows).to_csv(c.RESULTS / "trajectories_recovery.csv", index=False)


def write_mc():
    rng = np.random.default_rng(c.MC_SEED)
    folds = c.draw_anchor_folds(rng, c.MC_DRAWS)
    rows = []
    for i in range(c.MC_DRAWS):
        for j, d in enumerate((3, 7, 14)):
            rows.append({"draw": i, "time_d": d, **dict(zip(c.PARAM_NAMES, folds[i, j]))})
    pd.DataFrame(rows).to_csv(c.RESULTS / "mc_anchor_folds.csv", index=False)

    # Quantile table for the deterministic anchors.
    anchor = pd.DataFrame(rows).groupby("time_d")[list(c.PARAM_NAMES)].quantile([0.05, 0.5, 0.95]).unstack()
    anchor.to_csv(c.RESULTS / "mc_anchor_quantiles.csv")

    # A_primary fits to each MC draw, used only for the uncertainty propagation.
    fit_rows = []
    for i in range(c.MC_DRAWS):
        fit = c.fit_A_variant(folds[i], "A_primary")
        for j, name in enumerate(c.PARAM_NAMES):
            fit_rows.append({
                "draw": i, "parameter": name,
                "coef_1": fit["coefs"][j, 0], "coef_2": fit["coefs"][j, 1],
                "rmse_anchor": float(np.sqrt(np.mean(
                    (c.two_exp_at(c.ANCHOR_TIMES, fit["coefs"], fit["taus"])[:, j] - folds[i, :, j]) ** 2))),
                "fold_180": float(c.A_fold_at(180, fit)[j]),
                "fold_365": float(c.A_fold_at(365, fit)[j]),
            })
    pd.DataFrame(fit_rows).to_csv(c.RESULTS / "mc_a_fits.csv", index=False)

    fit_rows = []
    for i in range(c.MC_DRAWS):
        fit = c.fit_C_variant(folds[i], "C_primary")
        for j, name in enumerate(c.PARAM_NAMES):
            fit_rows.append({
                "draw": i, "parameter": name,
                "coef_1": fit["coefs"][j, 0], "coef_2": fit["coefs"][j, 1],
                "rmse_anchor": float(np.sqrt(np.mean(
                    (c.two_exp_at(c.ANCHOR_TIMES, fit["coefs"], fit["taus"])[:, j] - folds[i, :, j]) ** 2))),
                "fold_180": float(c.C_fold_at(180, fit)[j]),
                "fold_365": float(c.C_fold_at(365, fit)[j]),
            })
    pd.DataFrame(fit_rows).to_csv(c.RESULTS / "mc_c_fits.csv", index=False)


def main():
    write_provenance()
    write_anchor_table()
    write_a_fits()
    write_c_fits()
    write_trajectories()
    write_mc()
    summary = {
        "anchors": {name: {str(k): v for k, v in vals.items()} for name, vals in c.ANCHORS.items()},
        "A_variants": list(c.A_VARIANTS),
        "mc_draws": c.MC_DRAWS,
        "mc_seed": c.MC_SEED,
        "note": "A variants are demonstration scenarios, not fitted biological mechanisms.",
    }
    (c.RESULTS / "trajectory_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("stage 1 written:", c.RESULTS)


if __name__ == "__main__":
    main()
