"""Pre-compute the three one-dimensional mapping response curves.

For each route (alpha, D*, T1/2) and each duration (3/7/14 d), the model is
run over a grid of mapping scales x.  The ECS fold enters the model only
through this scale, so the curves are sufficient for:

* every least-squares fit of a mapping exponent / effective gain;
* every local Jacobian, singular-value and Fisher calculation;
* every profile-likelihood calculation.

Run for both the 26-state reference (`ecs_model`) and the 27-state EC model
(`ecs_model_ec`).  The 27-state run is a robustness check, not the primary
reference requested in the task.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import CSV_DIR
from ecs_data import matched_folds

# grid: 0.55 to 1.60 in steps of 0.05, includes 1.0 exactly
X_GRID = np.round(np.arange(0.55, 1.6001, 0.05), 10)
DURATIONS = ("3", "7", "14")
ROUTES = ("alpha", "Dstar", "T12")
KEY = {"alpha": "alpha_scale", "Dstar": "D_scale", "T12": "T12_scale"}


def _smooth_recovery_half(c, module):
    """Linearly interpolate the release curve to K+ half-recovery.

    The model's own release record is sampled every 0.05 s, which quantizes
    the reported half-time.  Interpolating between the bracketing samples
    keeps the same trajectory and the same threshold but avoids an artificial
    0.05 s grid in the likelihood.  The original quantized value is retained
    beside it for comparison with earlier tables.
    """
    kp = c["rec_release"][:, module.K_P]
    kp0 = float(kp[0])
    target = float(c["K_P"])
    half = target + (kp0 - target) * 0.5
    idx = np.where(kp <= half)[0]
    if len(idx) == 0:
        return float("nan")
    i = int(idx[0])
    if i == 0:
        return 0.0
    t0, t1 = (i - 1) * 0.05, i * 0.05
    y0, y1 = float(kp[i - 1]), float(kp[i])
    if y1 == y0:
        return float(t1)
    return t0 + (half - y0) / (y1 - y0) * (t1 - t0)


def _one_group(p, module):
    rec, x = module.simulate(p)
    m = module.steady_metrics(rec)
    c = module.challenge(p)
    return {
        "D_um": 2.0 * m["R"],
        "amplitude_um": 2.0 * (c["challenge_peakR"] - c["R_pre"]),
        "recovery_KP_s": c["recovery_KP_halftime_s"],
        "recovery_KP_smooth_s": _smooth_recovery_half(c, module),
        "K_P": m["K_P"],
    }


def evaluate_one(route: str, duration: str, x: float, model: str):
    if model == "26":
        import ecs_model as mod
        make_p = mod.make_p
    elif model == "27":
        import ecs_model_ec as mod
        make_p = mod.make_p
    else:
        raise ValueError(model)
    f = matched_folds(f"HU-{duration}", f"CON-{duration}")
    kwargs = {"alpha_scale": 1.0, "D_scale": 1.0, "T12_scale": 1.0}
    kwargs[KEY[route]] = x
    p = make_p(**kwargs)
    out = _one_group(p, mod)
    return {
        "model": f"{model}-state",
        "route": route,
        "duration_d": int(duration),
        "scale_x": float(x),
        "fold": float(f[route]),
        "scale_over_fold": float(x / f[route]),
        **out,
    }


def control(model: str):
    if model == "26":
        import ecs_model as mod
        make_p = mod.make_p
    else:
        import ecs_model_ec as mod
        make_p = mod.make_p
    return _one_group(make_p(), mod)


def _grid_with_folds():
    extra = []
    for d in DURATIONS:
        f = matched_folds(f"HU-{d}", f"CON-{d}")
        extra.extend(float(f[r]) for r in ROUTES)
    return np.unique(np.round(np.concatenate([X_GRID, np.array(extra)]), 10))


def run_model(model: str, n_jobs: int, force: bool):
    out_csv = CSV_DIR / f"response_curves_{model}.csv"
    if out_csv.exists() and not force:
        print("exists, skip", out_csv)
        return
    grid = _grid_with_folds()
    tasks = [(r, d, float(x)) for r in ROUTES for d in DURATIONS for x in grid]
    t0 = time.time()
    rows = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(evaluate_one)(r, d, x, model) for r, d, x in tasks
    )
    df = pd.DataFrame(rows)
    con = control(model)
    df.to_csv(out_csv, index=False)
    pd.DataFrame([{"model": f"{model}-state", **con}]).to_csv(
        CSV_DIR / f"control_{model}.csv", index=False
    )
    # Full model reference: all three measured folds applied together.
    ref_rows = []
    for d in DURATIONS:
        f = matched_folds(f"HU-{d}", f"CON-{d}")
        if model == "26":
            import ecs_model as mod
        else:
            import ecs_model_ec as mod
        p = mod.make_p(alpha_scale=f["alpha"], D_scale=f["Dstar"], T12_scale=f["T12"])
        ref_rows.append({"model": f"{model}-state", "duration_d": int(d), "condition": "HU", **_one_group(p, mod)})
    pd.DataFrame(ref_rows).to_csv(CSV_DIR / f"reference_full_{model}.csv", index=False)
    print(f"{model}-state response curves: {len(df)} rows, {time.time()-t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for model in ("26", "27"):
        run_model(model, args.jobs, args.force)


if __name__ == "__main__":
    main()
