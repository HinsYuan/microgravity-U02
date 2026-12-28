#!/usr/bin/env python3
"""Stage 2: drive the NVC model with instantaneous, time-dependent and recovery inputs.

All NVC values are model predictions, not measurements.  Each condition is
quasi-static at the day scale: the seconds-scale NVC model is integrated to its
attractor for the ECS fold assigned to that day.  Repeating this daily is
therefore equivalent to evaluating the NVC model independently at each day for
the same fold history; there is no additional day-scale NVC memory in this
model.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as c

N_JOBS = int(os.environ.get("NVC_N_JOBS", "12"))
USE_CACHE = os.environ.get("NVC_NO_CACHE", "0") != "1"


def key(model, mapping, a, d, t):
    return f"{model}|{mapping}|{a:.12g}|{d:.12g}|{t:.12g}"


def add_spec(state, group, model, mapping, folds, **meta):
    a, d, t = map(float, folds)
    k = key(model, mapping, a, d, t)
    state["conditions"][k] = {
        "key": k, "model": model, "mapping": mapping,
        "alpha": a, "Dstar": d, "T12half": t,
    }
    state["labels"].append({
        "group": group, "model": model, "mapping": mapping,
        "alpha": a, "Dstar": d, "T12half": t, "key": k, **meta,
    })


def build_labels():
    state = {"conditions": {}, "labels": []}
    # Exposure curves for A/B and static steps.
    for day in c.EXPOSURE_DAYS:
        add_spec(state, "exposure", "EC27", "rdc", c.B_fold_at(day),
                 version="B_primary", day=day)
        fit = c.fit_A_variant(c.ANCHOR_ARRAY, "A_primary")
        add_spec(state, "exposure", "EC27", "rdc", c.A_fold_at(day, fit),
                 version="A_primary", day=day)

    # Static-step comparisons (same ECS folds held from day 0).
    for day in c.KEY_TIMES:
        for anchor_day in (3, 7, 14):
            add_spec(state, "key_times", "EC27", "rdc",
                     c.step_fold_at(day, anchor_day=anchor_day),
                     version=f"S{anchor_day}", day=day)
    for day in c.KEY_TIMES:
        add_spec(state, "key_times", "EC27", "rdc", c.B_fold_at(day),
                 version="B_primary", day=day)
        fit = c.fit_A_variant(c.ANCHOR_ARRAY, "A_primary")
        add_spec(state, "key_times", "EC27", "rdc", c.A_fold_at(day, fit),
                 version="A_primary", day=day)

    # A-variant sensitivity.
    for variant in ("A_primary", "A_fastmid", "A_midslow", "A_uniform513",
                    "A_uniform576", "A_uniform1298", "A_common_tau",
                    "A_positive", "A_assign_endpoint", "A_assign_swap"):
        fit = c.fit_A_variant(c.ANCHOR_ARRAY, variant)
        for day in c.KEY_TIMES:
            add_spec(state, "a_variants", "EC27", "rdc", c.A_fold_at(day, fit),
                     version=variant, day=day)

    # Mapping sensitivity, at the B and A trajectories.
    fit = c.fit_A_variant(c.ANCHOR_ARRAY, "A_primary")
    for mapping in ("rdc", "diffusion", "both", "none"):
        for day in c.KEY_TIMES:
            add_spec(state, "mapping", "EC27", mapping, c.B_fold_at(day),
                     version="B_primary", day=day)
            add_spec(state, "mapping", "EC27", mapping, c.A_fold_at(day, fit),
                     version="A_primary", day=day)

    # Model-version sensitivity: EC27 vs the 26-state comparison that underlies
    # the numbers currently in 15_清稿.
    for model in ("EC27", "SMC26"):
        for day in c.KEY_TIMES:
            add_spec(state, "model_versions", model, "rdc", c.B_fold_at(day),
                     version="B_primary", day=day)
            add_spec(state, "model_versions", model, "rdc",
                     c.A_fold_at(day, fit), version="A_primary", day=day)
            add_spec(state, "model_versions", model, "rdc",
                     c.step_fold_at(day, anchor_day=14), version="S14", day=day)
            add_spec(state, "model_versions", model, "rdc",
                     c.C_fold_at(day, c.fit_C_variant(c.ANCHOR_ARRAY, "C_primary")),
                     version="C_primary", day=day)

    # ---- 26-state primary (the requested main version) ----
    fitC = c.fit_C_variant(c.ANCHOR_ARRAY, "C_primary")
    for day in c.EXPOSURE_DAYS:
        add_spec(state, "exposure26", "SMC26", "rdc", c.B_fold_at(day),
                 version="B_primary", day=day)
        add_spec(state, "exposure26", "SMC26", "rdc", c.C_fold_at(day, fitC),
                 version="C_primary", day=day)

    for mapping in ("rdc", "diffusion", "both", "none"):
        for day in c.KEY_TIMES:
            add_spec(state, "mapping26", "SMC26", mapping, c.B_fold_at(day),
                     version="B_primary", day=day)
            add_spec(state, "mapping26", "SMC26", mapping, c.C_fold_at(day, fitC),
                     version="C_primary", day=day)

    for variant in c.C_VARIANTS:
        fitv = c.fit_C_variant(c.ANCHOR_ARRAY, variant)
        for day in c.KEY_TIMES:
            add_spec(state, "c_variants26", "SMC26", "rdc",
                     c.C_fold_at(day, fitv), version=variant, day=day)

    # recovery after 30 d, 26-state primary
    b30 = c.B_fold_at(30)
    c30 = c.C_fold_at(30, fitC)
    for version, end30 in (("B_primary", b30), ("C_primary", c30)):
        for tau in c.RECOVERY_TAUS:
            for r in c.RECOVERY_DAYS:
                add_spec(state, "recovery26", "SMC26", "rdc",
                         c.recovery_fold_at(r, end30, tau),
                         version=version, tau=tau, recovery_start=30,
                         day_after_return=r)

    # Recovery after a 30 d exposure, with four recovery timescales.
    b30 = c.B_fold_at(30)
    a30 = c.A_fold_at(30, fit)
    b14 = c.B_fold_at(14)
    a14 = c.A_fold_at(14, fit)
    for version, end30 in (("B_primary", b30), ("A_primary", a30)):
        for tau in c.RECOVERY_TAUS:
            for r in c.RECOVERY_DAYS:
                add_spec(state, "recovery", "EC27", "rdc",
                         c.recovery_fold_at(r, end30, tau),
                         version=version, tau=tau, recovery_start=30,
                         day_after_return=r)
    for version, end14 in (("B_primary", b14), ("A_primary", a14)):
        for r in c.RECOVERY_DAYS:
            add_spec(state, "recovery", "EC27", "rdc",
                     c.recovery_fold_at(r, end14, 12.98),
                     version=version, tau=12.98, recovery_start=14,
                     day_after_return=r)

    # Monte-Carlo anchor uncertainty: B at its three anchors, A at all key times.
    mc = pd.read_csv(c.RESULTS / "mc_anchor_folds.csv")
    for draw, g in mc.groupby("draw"):
        g = g.sort_values("time_d")
        anchors = g[list(c.PARAM_NAMES)].to_numpy()
        # B: 3, 7, 14; longer B is the 14 d anchor (LOCF).
        for i, day in enumerate((3, 7, 14)):
            add_spec(state, "mc", "EC27", "rdc", anchors[i],
                     version="B_primary", draw=int(draw), day=day)
        # A: fit the same draw.
        fit_draw = c.fit_A_variant(anchors, "A_primary")
        for day in c.KEY_TIMES:
            add_spec(state, "mc", "EC27", "rdc", c.A_fold_at(day, fit_draw),
                     version="A_primary", draw=int(draw), day=day)

    # Monte-Carlo anchor uncertainty for the 26-state primary B/C comparison.
    for draw, g in mc.groupby("draw"):
        g = g.sort_values("time_d")
        anchors = g[list(c.PARAM_NAMES)].to_numpy()
        for i, day in enumerate((3, 7, 14)):
            add_spec(state, "mc26", "SMC26", "rdc", anchors[i],
                     version="B_primary", draw=int(draw), day=day)
        fit_draw = c.fit_C_variant(anchors, "C_primary")
        for day in (3, 7, 14, 30, 90, 180):
            add_spec(state, "mc26", "SMC26", "rdc", c.C_fold_at(day, fit_draw),
                     version="C_primary", draw=int(draw), day=day)
    return state


def run_one(item):
    k, p = item
    m = c.nvc_condition(p["model"], p["alpha"], p["Dstar"], p["T12half"],
                        mapping=p["mapping"])
    return {"key": k, **p, **m}


def main():
    t0 = time.time()
    state = build_labels()
    conds = state["conditions"]
    labels = pd.DataFrame(state["labels"])
    print(f"unique NVC conditions: {len(conds)}; label rows: {len(labels)}", flush=True)

    cache_path = c.RESULTS / "nvc_condition_cache.csv"
    if cache_path.exists() and USE_CACHE:
        cache = pd.read_csv(cache_path)
        have = {}
        for _, r in cache.iterrows():
            have[str(r["key"])] = r.to_dict()
        print(f"cache rows: {len(have)}", flush=True)
    else:
        have = {}

    missing = [(k, v) for k, v in conds.items() if k not in have]
    print(f"running {len(missing)} conditions on {N_JOBS} workers", flush=True)

    if missing:
        out = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(
            delayed(run_one)(item) for item in missing)
        for row in out:
            have[row["key"]] = row
        new_df = pd.DataFrame(out)
        if cache_path.exists() and USE_CACHE:
            old = pd.read_csv(cache_path)
            cache = pd.concat([old, new_df], ignore_index=True).drop_duplicates("key")
        else:
            cache = new_df
        cache.to_csv(cache_path, index=False)

    res = pd.DataFrame(list(have.values()))
    res = res[["key", "K_P", "diameter", "amplitude", "recovery_KP_s",
               "recovery_R_s", "challenge_peakR", "challenge_R_pre", "K_P_pre"]]
    labels = labels.merge(res, on="key", how="left")
    if labels["diameter"].isna().any():
        raise RuntimeError("some NVC conditions did not run")

    # Controls for normalization (one per model).
    controls = []
    for model in ("EC27", "SMC26"):
        m = c.control_metrics(model)
        controls.append({"model": model, **m})
    controls = pd.DataFrame(controls)
    controls.to_csv(c.RESULTS / "nvc_control.csv", index=False)

    labels = labels.merge(controls, on="model", suffixes=("", "_ctrl"))
    labels["diameter_pct"] = 100.0 * (labels["diameter"] / labels["diameter_ctrl"] - 1.0)
    labels["amplitude_pct"] = 100.0 * (labels["amplitude"] / labels["amplitude_ctrl"] - 1.0)
    labels["kp_recovery_pct"] = 100.0 * (labels["recovery_KP_s"] / labels["recovery_KP_s_ctrl"] - 1.0)
    labels["K_P_pct"] = 100.0 * (labels["K_P"] / labels["K_P_ctrl"] - 1.0)

    # Rename for readability in downstream tables.
    labels = labels.rename(columns={
        "diameter": "diameter_um",
        "amplitude": "Kp_amplitude_um",
        "recovery_KP_s": "kp_recovery_s",
    })
    labels.to_csv(c.RESULTS / "nvc_all_rows.csv", index=False)

    for group in labels["group"].unique():
        sub = labels[labels["group"] == group]
        sub.to_csv(c.RESULTS / f"nvc_{group}.csv", index=False)

    meta = {
        "n_unique_conditions": len(conds),
        "n_label_rows": int(len(labels)),
        "n_cache_missing": len(missing),
        "n_jobs": N_JOBS,
        "elapsed_s": time.time() - t0,
        "model": "SMC26 primary; EC27 and A-version sensitivity",
        "mapping_primary": "rdc (T1/2 -> Rdc)",
        "quasi_static_note": "day-scale NVC is evaluated at each day's ECS folds; no slow NVC state",
    }
    (c.RESULTS / "nvc_run_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
