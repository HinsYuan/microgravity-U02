"""Layer A fits and structural/practical identifiability for the three
simplified ECS-to-NVC mappings.

The reference is the 26-state model with all three measured folds applied
(the "complete" reference requested in the task).  The 27-state EC model is
run as a pre-specified robustness check.

The fit is deliberately model-internal: the observations are the model's own
outputs at 3/7/14 d, not NVC measurements.  A known Gaussian output scale of
5% of control is assumed only to make chi-square/AIC/BIC and profile
likelihood explicit; it is an analysis assumption, not a measured NVC error.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2 as chi2dist

from common import CSV_DIR

MODELS = tuple(os.environ.get("MAPPING_MODELS", "26,27").split(","))
DUR = (3, 7, 14)
OUTS = ("D", "amp", "t")
COL = {"D": "D_um", "amp": "amplitude_um", "t": "recovery_KP_smooth_s"}
LABEL = {"D": "baseline diameter", "amp": "K+-evoked dilation amplitude", "t": "K+ recovery half-time"}
ROUTES = ("alpha", "Dstar", "T12")
ROUTE_LABEL = {"alpha": "alpha", "Dstar": "D*", "T12": "T1/2"}
# Assumed NVC-output scale, in percentage points of the control.  Equal for
# the three readouts after expressing each as a relative change.  This is a
# sensitivity/tolerance assumption, not an empirical NVC SD.
SIGMA_PCT = 5.0
S_BOUNDS = (0.9, 1.1)
G_BOUNDS = (0.0, 2.0)


def _interp(df, route, d, out):
    q = df[(df.route == route) & (df.duration_d == d)][["scale_x", COL[out]]].dropna()
    q = q.sort_values("scale_x")
    if len(q) < 4:
        raise RuntimeError(f"too few finite points for {route} {d} {out}")
    return PchipInterpolator(q.scale_x.values, q[COL[out]].values)


def load_model(model: str):
    df = pd.read_csv(CSV_DIR / f"response_curves_{model}.csv")
    control = pd.read_csv(CSV_DIR / f"control_{model}.csv").iloc[0]
    ref = pd.read_csv(CSV_DIR / f"reference_full_{model}.csv").set_index("duration_d")
    curves = {}
    for route in ROUTES:
        for d in DUR:
            for out in OUTS:
                curves[(route, d, out)] = _interp(df, route, d, out)
    folds = {
        route: {
            d: float(df[(df.route == route) & (df.duration_d == d)].fold.iloc[0])
            for d in DUR
        }
        for route in ROUTES
    }
    target = {
        (out, d): 100.0 * (float(ref.loc[d, COL[out]]) / float(control[COL[out]]) - 1.0)
        for out in OUTS for d in DUR
    }
    ctrl = {out: float(control[COL[out]]) for out in OUTS}
    return df, curves, folds, target, ctrl


def pred_rel(curves, folds, route, s, gamma, ctrl, scale_x=None):
    """Relative (control=0) predictions, percent, keyed by (out, duration)."""
    out = {}
    for d in DUR:
        x = float(scale_x[d]) if scale_x is not None else s * folds[route][d] ** gamma
        for o in OUTS:
            out[(o, d)] = 100.0 * (float(curves[(route, d, o)](x)) / ctrl[o] - 1.0)
    return out


def chi2_of(rel, target, outs=OUTS):
    e = [((rel[(o, d)] - target[(o, d)]) / SIGMA_PCT) ** 2 for d in DUR for o in outs]
    return float(np.sum(e))


def sign_pattern(vals):
    return tuple(int(np.sign(v)) for v in vals)


def biphasic_match(rel, target, outs=OUTS):
    ok = True
    for o in outs:
        ref = [np.sign(target[(o, d)]) for d in DUR]
        prd = [np.sign(rel[(o, d)]) for d in DUR]
        if tuple(prd) != tuple(ref):
            ok = False
    return bool(ok)


def fit_route(curves, folds, target, ctrl, route, fixed_s=None):
    """Return 2-parameter (or 1-parameter) weighted least-squares fit."""
    if fixed_s is None:
        # coarse 2-D grid then local polish
        ss = np.linspace(*S_BOUNDS, 41)
        gs = np.linspace(*G_BOUNDS, 81)
        best = (np.inf, 1.0, 1.0)
        for s in ss:
            for g in gs:
                e = 0.0
                for d in DUR:
                    x = s * folds[route][d] ** g
                    for o in OUTS:
                        p = 100.0 * (float(curves[(route, d, o)](x)) / ctrl[o] - 1.0)
                        e += ((p - target[(o, d)]) / SIGMA_PCT) ** 2
                if e < best[0]:
                    best = (e, s, g)
        def obj(v):
            s, g = v
            e = 0.0
            for d in DUR:
                x = s * folds[route][d] ** g
                for o in OUTS:
                    p = 100.0 * (float(curves[(route, d, o)](x)) / ctrl[o] - 1.0)
                    e += ((p - target[(o, d)]) / SIGMA_PCT) ** 2
            return e
        res = minimize(obj, [best[1], best[2]], method="L-BFGS-B",
                       bounds=[S_BOUNDS, G_BOUNDS], options={"ftol": 1e-12})
        s, g = (float(res.x[0]), float(res.x[1])) if res.success else (best[1], best[2])
        # explicit relative dictionary
        rel = {}
        for d in DUR:
            x = s * folds[route][d] ** g
            for o in OUTS:
                rel[(o, d)] = 100.0 * (float(curves[(route, d, o)](x)) / ctrl[o] - 1.0)
        return {"s": s, "gamma": g, "chi2": obj([s, g]), "rel": rel, "k": 2}
    else:
        def obj(g):
            e = 0.0
            for d in DUR:
                x = fixed_s * folds[route][d] ** g
                for o in OUTS:
                    p = 100.0 * (float(curves[(route, d, o)](x)) / ctrl[o] - 1.0)
                    e += ((p - target[(o, d)]) / SIGMA_PCT) ** 2
            return e
        res = minimize_scalar(obj, bounds=G_BOUNDS, method="bounded",
                              options={"xatol": 1e-9})
        g = float(res.x)
        rel = {}
        for d in DUR:
            x = fixed_s * folds[route][d] ** g
            for o in OUTS:
                rel[(o, d)] = 100.0 * (float(curves[(route, d, o)](x)) / ctrl[o] - 1.0)
        return {"s": fixed_s, "gamma": g, "chi2": obj(g), "rel": rel, "k": 1}


def profile_route(curves, folds, target, ctrl, route, outs=OUTS):
    """2-D profile over (s, gamma), returned on a grid plus profile CIs."""
    ss = np.linspace(*S_BOUNDS, 81)
    gs = np.linspace(*G_BOUNDS, 201)
    S, G = np.meshgrid(ss, gs, indexing="ij")
    chi = np.zeros_like(S)
    for d in DUR:
        X = S * (folds[route][d] ** G)
        for o in outs:
            # evaluate all grid points
            y = curves[(route, d, o)](X.ravel()).reshape(X.shape)
            p = 100.0 * (y / ctrl[o] - 1.0)
            chi += ((p - target[(o, d)]) / SIGMA_PCT) ** 2
    i, j = np.unravel_index(np.argmin(chi), chi.shape)
    best = float(chi[i, j])
    s_hat, g_hat = float(ss[i]), float(gs[j])
    n = len(outs) * len(DUR)
    df = n - 2
    pval = float(chi2dist.sf(best, df)) if df > 0 else float("nan")
    rejected = bool(pval < 0.05)
    # one-dimensional profiles
    prof_s = chi.min(axis=1)
    prof_g = chi.min(axis=0)
    out = {"best_chi2": best, "s_hat": s_hat, "g_hat": g_hat, "df": df,
           "p_value": pval, "fit_rejected": rejected, "n": n,
           "ss": ss, "gs": gs, "chi": chi, "prof_s": prof_s, "prof_g": prof_g}
    for name, vals, prof in (("s", ss, prof_s), ("gamma", gs, prof_g)):
        acc = vals[prof - best <= 3.841459]
        ci_low, ci_high = float(acc.min()), float(acc.max())
        width = ci_high - ci_low
        prior = (S_BOUNDS[1] - S_BOUNDS[0]) if name == "s" else (G_BOUNDS[1] - G_BOUNDS[0])
        clipped_low = bool(np.isclose(ci_low, vals.min()))
        clipped_high = bool(np.isclose(ci_high, vals.max()))
        out[name] = {
            "ml": s_hat if name == "s" else g_hat,
            "ci_low": ci_low, "ci_high": ci_high,
            "width_ratio": width / prior,
            "strength": max(0.0, 1.0 - width / prior),
            "clipped_low": clipped_low, "clipped_high": clipped_high,
        }
    return out


def profile_gamma_fixed_s(curves, folds, target, ctrl, route, outs=OUTS):
    """Profile gamma with the mapping gain calibrated to s=1."""
    gs = np.linspace(*G_BOUNDS, 2001)
    chi = np.zeros_like(gs)
    for d in DUR:
        X = folds[route][d] ** gs
        for o in outs:
            y = curves[(route, d, o)](X)
            p = 100.0 * (y / ctrl[o] - 1.0)
            chi += ((p - target[(o, d)]) / SIGMA_PCT) ** 2
    i = int(np.argmin(chi)); best = float(chi[i]); g_hat = float(gs[i])
    n = len(outs) * len(DUR); df = n - 1
    pval = float(chi2dist.sf(best, df))
    acc = gs[chi - best <= 3.841459]
    return {"n": n, "df": df, "gamma_hat": g_hat, "best_chi2": best,
            "p_value": pval, "fit_rejected": bool(pval < 0.05),
            "ci_low": float(acc.min()), "ci_high": float(acc.max()),
            "width_ratio": float((acc.max() - acc.min()) / (G_BOUNDS[1] - G_BOUNDS[0]))}


def route_svd(curves, folds, ctrl, route, fixed_s=1.0, gamma=1.0):
    """Weighted local Jacobian of one route at its measured fold.

    Parameters are (s,gamma); the other two routes are off.  Outputs are the
    nine relative changes (3 readouts x 3 durations).  Rows are divided by
    SIGMA_PCT, so singular values are in units of assumed noise SD.
    """
    J = np.zeros((len(DUR) * len(OUTS), 2))
    r = 0
    for d in DUR:
        f = folds[route][d]
        x = fixed_s * f ** gamma
        for o in OUTS:
            y0 = float(curves[(route, d, o)](x))
            fprime = float(curves[(route, d, o)].derivative()(x))
            # derivatives of relative output (%) wrt s and gamma
            dy_dx = 100.0 * fprime / ctrl[o]
            J[r, 0] = dy_dx * (f ** gamma)
            J[r, 1] = dy_dx * (fixed_s * f ** gamma * np.log(f))
            r += 1
    base = J / SIGMA_PCT
    u, sv, vt = np.linalg.svd(base, full_matrices=False)
    return base, sv, vt


def main():
    fits_rows = []
    pred_rows = []
    svd_rows = []
    fisher_rows = []
    profile_rows = []
    gamma1p_rows = []
    equivalence_rows = []

    for model in MODELS:
        df, curves, folds, target, ctrl = load_model(model)
        main_fits = {}
        for route in ROUTES:
            fit2 = fit_route(curves, folds, target, ctrl, route, fixed_s=None)
            fit1 = fit_route(curves, folds, target, ctrl, route, fixed_s=1.0)
            main_fits[route] = fit2
            for fit_type, fit in (("free_gain_2p", fit2), ("calibrated_1p", fit1)):
                n = 9
                k = fit["k"]
                chi = fit["chi2"]
                aic = chi + 2 * k
                bic = chi + k * np.log(n)
                rmse = np.sqrt(np.mean([(fit["rel"][(o, d)] - target[(o, d)]) ** 2
                                        for o in OUTS for d in DUR]))
                corr = float(np.corrcoef(
                    [fit["rel"][(o, d)] for o in OUTS for d in DUR],
                    [target[(o, d)] for o in OUTS for d in DUR])[0, 1])
                fits_rows.append({
                    "model": f"{model}-state", "route": route, "fit_type": fit_type,
                    "s": fit["s"], "gamma": fit["gamma"], "n": n, "k": k,
                    "chi2": chi, "RMSE_pct": rmse, "AIC": aic, "BIC": bic,
                    "p_value": float(chi2dist.sf(chi, n - k)),
                    "biphasic_match": biphasic_match(fit["rel"], target),
                    "corr_pred_target": corr,
                    "target_reference": "26-state full model" if model == "26" else "27-state full model",
                })
            # predictions and input-CI bands for both fit types
            route_input = {"alpha": "alpha", "Dstar": "Dstar", "T12": "T12_clearance"}[route]
            fci = pd.read_csv(CSV_DIR / "layerB_input_folds_ci.csv")
            for fit_type, fit_band in (("free_gain_2p", fit2), ("calibrated_1p", fit1)):
                for d in DUR:
                    for o in OUTS:
                        pred = fit_band["rel"][(o, d)]
                        row = fci[(fci.duration_d == d) & (fci.input == route_input)].iloc[0]
                        s_hat = fit_band["s"]; g_hat = fit_band["gamma"]
                        lo = 100.0 * (float(curves[(route, d, o)](s_hat * float(row.ci_low) ** g_hat)) / ctrl[o] - 1.0)
                        hi = 100.0 * (float(curves[(route, d, o)](s_hat * float(row.ci_high) ** g_hat)) / ctrl[o] - 1.0)
                        pred_rows.append({
                            "model": f"{model}-state", "route": route, "fit_type": fit_type,
                            "duration_d": d, "output": o, "target_pct": target[(o, d)],
                            "fit_pct": pred, "band_low_pct": min(lo, hi),
                            "band_high_pct": max(lo, hi),
                            "band_source": "Luo input 95% CI propagated at fitted s,gamma",
                        })
            # structural SVD / Fisher at measured fold, calibrated s=1,gamma=1
            base, sv, vt = route_svd(curves, folds, ctrl, route)
            for i, val in enumerate(sv):
                svd_rows.append({
                    "model": f"{model}-state", "scope": "single_route", "route": route,
                    "parameter_set": "s,gamma (other routes off)", "component": i + 1,
                    "singular_value": float(val), "unweighted_rank": int(np.linalg.matrix_rank(
                        base * SIGMA_PCT, tol=1e-10)),
                    "condition_number": float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
                })
            FIM = base.T @ base
            eig = np.linalg.eigvalsh(FIM)
            cov = np.linalg.pinv(FIM)
            se = np.sqrt(np.diag(cov))
            corr_par = cov[0, 1] / (se[0] * se[1])
            fisher_rows.append({
                "model": f"{model}-state", "scope": "single_route", "route": route,
                "parameters": "s,gamma", "eig1": float(eig[0]), "eig2": float(eig[1]),
                "condition_number": float(eig[-1] / max(eig[0], 1e-300)),
                "se_s": float(se[0]), "se_gamma": float(se[1]),
                "corr_s_gamma": float(corr_par),
            })
            # profile CIs for each single output and all outputs
            for scope_name, outs in (("all", OUTS), ("D", ("D",)), ("amp", ("amp",)), ("t", ("t",))):
                pr = profile_route(curves, folds, target, ctrl, route, outs=outs)
                for param in ("s", "gamma"):
                    q = pr[param]
                    profile_rows.append({
                        "model": f"{model}-state", "route": route, "scope": scope_name,
                        "n": pr["n"], "df": pr["df"], "param": param,
                        "ml": q["ml"], "ci_low": q["ci_low"], "ci_high": q["ci_high"],
                        "width_ratio": q["width_ratio"], "strength": q["strength"],
                        "clipped_low": q["clipped_low"], "clipped_high": q["clipped_high"],
                        "best_chi2": pr["best_chi2"], "p_value": pr["p_value"],
                        "fit_rejected": pr["fit_rejected"],
                        "s_hat": pr["s_hat"], "gamma_hat": pr["g_hat"],
                    })
            for scope_name, outs in (("all", OUTS), ("D", ("D",)), ("amp", ("amp",)), ("t", ("t",))):
                pr1 = profile_gamma_fixed_s(curves, folds, target, ctrl, route, outs=outs)
                gamma1p_rows.append({
                    "model": f"{model}-state", "route": route, "scope": scope_name,
                    "n": pr1["n"], "df": pr1["df"], "param": "gamma",
                    "s_fixed": 1.0, "ml": pr1["gamma_hat"],
                    "ci_low": pr1["ci_low"], "ci_high": pr1["ci_high"],
                    "width_ratio": pr1["width_ratio"],
                    "strength": max(0.0, 1.0 - pr1["width_ratio"]),
                    "best_chi2": pr1["best_chi2"], "p_value": pr1["p_value"],
                    "fit_rejected": pr1["fit_rejected"],
                })
            # output equivalence between routes (identity mapping)
            # evaluated once per route and compared after the loop
        # route-to-route equivalence at identity mapping
        preds = {}
        for route in ROUTES:
            preds[route] = pred_rel(curves, folds, route, 1.0, 1.0, ctrl)
        for a in ROUTES:
            for b in ROUTES:
                if a >= b:
                    continue
                diff = np.array([preds[a][(o, d)] - preds[b][(o, d)] for o in OUTS for d in DUR])
                equivalence_rows.append({
                    "model": f"{model}-state", "route_a": a, "route_b": b,
                    "max_abs_diff_pct": float(np.max(np.abs(diff))),
                    "rms_diff_pct": float(np.sqrt(np.mean(diff ** 2))),
                    "max_abs_diff_over_sigma": float(np.max(np.abs(diff)) / SIGMA_PCT),
                    "equivalent_at_5pct": bool(np.max(np.abs(diff)) < 1.96 * SIGMA_PCT),
                })
        # also compare each route to the full reference
        for route in ROUTES:
            diff = np.array([preds[route][(o, d)] - target[(o, d)] for o in OUTS for d in DUR])
            equivalence_rows.append({
                "model": f"{model}-state", "route_a": route, "route_b": "full_reference",
                "max_abs_diff_pct": float(np.max(np.abs(diff))),
                "rms_diff_pct": float(np.sqrt(np.mean(diff ** 2))),
                "max_abs_diff_over_sigma": float(np.max(np.abs(diff)) / SIGMA_PCT),
                "equivalent_at_5pct": bool(np.max(np.abs(diff)) < 1.96 * SIGMA_PCT),
            })

    fits = pd.DataFrame(fits_rows)
    # AIC/BIC deltas and weights, separately within model and fit_type
    for (model, fit_type), idx in fits.groupby(["model", "fit_type"]).groups.items():
        sub = fits.loc[idx].copy()
        best = sub.AIC.min()
        fits.loc[idx, "delta_AIC"] = sub.AIC - best
        fits.loc[idx, "delta_BIC"] = sub.BIC - sub.BIC.min()
        w = np.exp(-0.5 * (sub.AIC - best))
        fits.loc[idx, "AIC_weight"] = w / w.sum()
    fits.to_csv(CSV_DIR / "layerA_fits.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(CSV_DIR / "layerA_predictions.csv", index=False)
    pd.DataFrame(svd_rows).to_csv(CSV_DIR / "identifiability_svd.csv", index=False)
    pd.DataFrame(fisher_rows).to_csv(CSV_DIR / "identifiability_fisher.csv", index=False)
    pd.DataFrame(profile_rows).to_csv(CSV_DIR / "identifiability_profile_cells.csv", index=False)
    pd.DataFrame(gamma1p_rows).to_csv(CSV_DIR / "identifiability_profile_gamma_1p.csv", index=False)
    pd.DataFrame(equivalence_rows).to_csv(CSV_DIR / "output_equivalence.csv", index=False)
    print(fits.round(3).to_string(index=False))
    print("\nprofile cells:", len(profile_rows), "SVD rows:", len(svd_rows))


if __name__ == "__main__":
    main()
