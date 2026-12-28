"""Sobol total-effect sensitivity of the 26-state NVC outputs to the mapping
parameters at 7 days.

Two three-parameter sets are used: mapping exponents gamma (with calibrated
gain s=1) and mapping gains s (with gamma=1).  Ranges are analysis priors
(0--2 for exponents, 0.9--1.1 for gains), not measurement intervals.  The
sample/output table and the analysed indices are both saved.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze

from common import CSV_DIR
from ecs_data import matched_folds

NS = 32
SEED = 20261228
OUTS = ("K_P", "D", "amp", "t")


def _smooth_half(c, mod):
    kp = c["rec_release"][:, mod.K_P]
    kp0 = float(kp[0]); target = float(c["K_P"])
    half = target + (kp0 - target) * 0.5
    idx = np.where(kp <= half)[0]
    if len(idx) == 0:
        return float("nan")
    i = int(idx[0])
    if i == 0:
        return 0.0
    t0, t1 = (i - 1) * 0.05, i * 0.05
    y0, y1 = float(kp[i - 1]), float(kp[i])
    return t0 + (half - y0) / (y1 - y0) * (t1 - t0) if y1 != y0 else t1


def evaluate(v, kind, fold):
    import ecs_model as mod
    gamma_alpha = gamma_D = gamma_T = 1.0
    s_alpha = s_D = s_T = 1.0
    if kind == "gamma":
        gamma_alpha, gamma_D, gamma_T = v
    else:
        s_alpha, s_D, s_T = v
    xa = s_alpha * fold["alpha"] ** gamma_alpha
    xd = s_D * fold["Dstar"] ** gamma_D
    xt = s_T * fold["T12"] ** gamma_T
    p = mod.make_p(alpha_scale=xa, D_scale=xd, T12_scale=xt)
    rec, _ = mod.simulate(p)
    m = mod.steady_metrics(rec)
    c = mod.challenge(p)
    return np.array([m["K_P"], 2.0 * m["R"],
                     2.0 * (c["challenge_peakR"] - c["R_pre"]),
                     _smooth_half(c, mod)])


def main():
    fold = matched_folds("HU-7", "CON-7")
    all_rows = []
    sample_rows = []
    for kind, names, bounds in (
        ("gamma", ["gamma_alpha", "gamma_Dstar", "gamma_T12"], [[0.0, 2.0]] * 3),
        ("scale", ["s_alpha", "s_Dstar", "s_T12"], [[0.9, 1.1]] * 3),
    ):
        problem = {"num_vars": 3, "names": names, "bounds": bounds}
        X = sobol_sample.sample(problem, NS, calc_second_order=False, seed=SEED)
        Y = np.asarray(Parallel(n_jobs=12, prefer="processes")(
            delayed(evaluate)(row, kind, fold) for row in X), dtype=float)
        for j, out in enumerate(OUTS):
            si = sobol_analyze.analyze(problem, Y[:, j], calc_second_order=False,
                                       print_to_console=False)
            for i, p in enumerate(names):
                all_rows.append({
                    "parameterization": kind, "output": out, "parameter": p,
                    "S1": float(si["S1"][i]), "S1_conf": float(si["S1_conf"][i]),
                    "ST": float(si["ST"][i]), "ST_conf": float(si["ST_conf"][i]),
                    "sample_N": NS, "seed": SEED,
                    "range": "0-2 (exponent)" if kind == "gamma" else "0.9-1.1 (gain)",
                })
        for row, y in zip(X, Y):
            sample_rows.append({
                "parameterization": kind,
                **{n: float(v) for n, v in zip(names, row)},
                **{o: float(y[j]) for j, o in enumerate(OUTS)},
            })
    pd.DataFrame(all_rows).to_csv(CSV_DIR / "sobol_mapping_parameters_26_7d.csv", index=False)
    pd.DataFrame(sample_rows).to_csv(CSV_DIR / "sobol_mapping_samples_26_7d.csv", index=False)
    print(pd.DataFrame(all_rows).to_string(index=False))


if __name__ == "__main__":
    main()
