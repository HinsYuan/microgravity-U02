"""Shared definitions for the time-dependent ECS demonstration.

This module is read-only with respect to the two source projects
(microgravity1_RE and microgravity3).  All new outputs are written under the
current 05_时间依赖ECS directory by the stage scripts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

MG3_SRC = HERE.parents[1] / "model"
if str(MG3_SRC) not in sys.path:
    sys.path.insert(0, str(MG3_SRC))

# Keep both model versions available:
#   EC27  = 27-state EC-SMC model, the main model of the microgravity3 manuscript
#   SMC26 = 26-state reduced comparison, equal to the version behind the numbers
#           currently written in 15_清稿
import ecs_data as ecsdata  # noqa: E402
import ecs_model as ecs26  # noqa: E402
import ecs_model_ec as ecs27  # noqa: E402

MODEL_MODULES = {"EC27": ecs27, "SMC26": ecs26}
MODEL_LABELS = {
    "EC27": "27-state EC-SMC",
    "SMC26": "26-state SMC-Kir",
}

# ---------------------------------------------------------------------------
# Luo et al. (2024) anchors, N = 6 rats/group, time-matched control
# ---------------------------------------------------------------------------
ANCHOR_TIMES = np.array([3.0, 7.0, 14.0])
PARAM_NAMES = ("alpha", "Dstar", "T12half")
PARAM_LABELS = {
    "alpha": r"$\alpha$ volume-ratio fold",
    "Dstar": r"$D^*$ fold",
    "T12half": r"$T_{1/2}$ half-life fold",
}
PARAM_LABELS_CN = {
    "alpha": "α（体积比）",
    "Dstar": "D*（有效扩散）",
    "T12half": "T1/2（半衰期）",
}


def anchor_folds() -> dict[str, dict[int, float]]:
    """Return deterministic matched folds at 3/7/14 d.

    Keys are 'alpha', 'Dstar', and 'T12half'.  T12half > 1 means a longer
    tracer half-life (slower clearance); T12_clearance = 1/T12half is the
    scale passed to the NVC model.
    """
    out = {k: {} for k in PARAM_NAMES}
    for d in (3, 7, 14):
        hu = ecsdata.GROUPS[f"HU-{d}"]
        con = ecsdata.GROUPS[f"CON-{d}"]
        out["alpha"][d] = ecsdata.alpha_fold(hu["alpha"], con["alpha"])
        out["Dstar"][d] = hu["Dstar"] / con["Dstar"]
        out["T12half"][d] = hu["T12"] / con["T12"]
    return out


ANCHORS = anchor_folds()


def _fold_array(anchors: dict[str, dict[int, float]], time) -> np.ndarray:
    """Fold values (3,) at a scalar time from a dict of anchors."""
    return np.array([anchors[k][int(time)] for k in PARAM_NAMES], dtype=float)


ANCHOR_ARRAY = np.array([_fold_array(ANCHORS, d) for d in ANCHOR_TIMES])  # (3,3)


# ---------------------------------------------------------------------------
# Analysis grids
# ---------------------------------------------------------------------------
EXPOSURE_DAYS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 21, 25, 30, 45, 60,
                 90, 120, 150, 180, 240, 365]
KEY_TIMES = [3, 7, 14, 30, 90, 180, 365]
RECOVERY_DAYS = [0, 1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60]
RECOVERY_TAUS = [5.13, 5.76, 12.98, 38.63]
MC_DRAWS = 100
MC_SEED = 20261228

# ---------------------------------------------------------------------------
# A: mentor-prior two-timescale relaxation, fitted to the three anchors
# ---------------------------------------------------------------------------
def _design_two(time, taus) -> np.ndarray:
    t = np.asarray(time, dtype=float)
    return np.column_stack([1.0 - np.exp(-t / taus[0]),
                            1.0 - np.exp(-t / taus[1])])


def fit_two_exponential(anchors: np.ndarray, taus=(5.13, 12.98),
                        bounds=(-2.0, 2.0)) -> np.ndarray:
    """Least-squares A_f, A_s for each ECS parameter at 3/7/14 d."""
    anchors = np.asarray(anchors, dtype=float)
    y = anchors - 1.0
    X = _design_two(ANCHOR_TIMES, taus)
    coefs = []
    x0 = np.zeros(2) if bounds[0] < 0.0 < bounds[1] else np.full(2, 0.05)
    for j in range(3):
        r = least_squares(lambda c: X @ c - y[:, j],
                          x0=x0, bounds=bounds)
        coefs.append(r.x)
    return np.asarray(coefs)


def fit_single_exponential(anchors: np.ndarray, tau=5.13) -> np.ndarray:
    anchors = np.asarray(anchors, dtype=float)
    y = anchors - 1.0
    x = 1.0 - np.exp(-ANCHOR_TIMES / tau)
    return np.array([float(x @ y[:, j] / (x @ x)) for j in range(3)])


def fit_common_tau(anchors: np.ndarray) -> tuple[float, np.ndarray]:
    """One common tau for all three parameters, separate amplitude per parameter."""
    anchors = np.asarray(anchors, dtype=float)
    y = anchors - 1.0

    def residual(p):
        tau = np.exp(p[0])
        amps = p[1:]
        pred = np.column_stack([
            amps[j] * (1.0 - np.exp(-ANCHOR_TIMES / tau)) for j in range(3)
        ])
        return (pred - y).ravel()

    r = least_squares(residual, [np.log(8.0), 0.05, 0.1, 0.1],
                      bounds=([np.log(1.0), -2, -2, -2],
                              [np.log(60.0), 2, 2, 2]))
    return float(np.exp(r.x[0])), np.asarray(r.x[1:])


def fit_three_term_exact(anchors: np.ndarray,
                         taus=(5.13, 5.76, 12.98)) -> np.ndarray:
    """Exact solve with three fixed timescales.  Diagnostic only; ill-conditioned."""
    anchors = np.asarray(anchors, dtype=float)
    X = np.column_stack([1.0 - np.exp(-ANCHOR_TIMES / t) for t in taus])
    return np.linalg.solve(X, anchors - 1.0).T  # (3 params, 3 comps)


def two_exp_at(day, coefs, taus=(5.13, 12.98)) -> np.ndarray:
    """Fold vector (3,) at a scalar or array day; shape (len(day),3)."""
    t = np.atleast_1d(np.asarray(day, dtype=float))
    out = np.empty((len(t), 3))
    for j in range(3):
        out[:, j] = 1.0 + (coefs[j, 0] * (1.0 - np.exp(-t / taus[0])) +
                           coefs[j, 1] * (1.0 - np.exp(-t / taus[1])))
    return out[0] if np.ndim(day) == 0 else out


def single_exp_at(day, amps, tau) -> np.ndarray:
    t = np.atleast_1d(np.asarray(day, dtype=float))
    out = 1.0 + (1.0 - np.exp(-t / tau))[:, None] * np.asarray(amps)[None, :]
    return out[0] if np.ndim(day) == 0 else out


# ---------------------------------------------------------------------------
# B: data-anchored piecewise-linear exposure and LOCF beyond 14 d
# ---------------------------------------------------------------------------
def B_fold_at(day, anchors: np.ndarray = ANCHOR_ARRAY) -> np.ndarray:
    """Piecewise linear through 0/3/7/14 d; held at the 14 d anchor afterwards.

    The hold is an explicit last-observation-carried-forward convention, not a
    fitted plateau.  A scalar or array day returns (3,) or (len(day),3).
    """
    t = np.atleast_1d(np.asarray(day, dtype=float))
    x = np.array([0.0, 3.0, 7.0, 14.0])
    out = np.empty((len(t), 3))
    for j in range(3):
        xx = np.r_[1.0, anchors[:, j]]
        out[:, j] = np.where(t <= 14.0, np.interp(np.minimum(t, 14.0), x, xx),
                             anchors[-1, j])
    return out[0] if np.ndim(day) == 0 else out


def step_fold_at(day, anchors: np.ndarray = ANCHOR_ARRAY, anchor_day=14):
    v = anchors[np.where(ANCHOR_TIMES == anchor_day)[0][0]].copy()
    t = np.atleast_1d(np.asarray(day, dtype=float))
    out = np.repeat(v[None, :], len(t), axis=0)
    return out[0] if np.ndim(day) == 0 else out


def recovery_fold_at(day_after_return, end_folds, tau) -> np.ndarray:
    """First-order return of all three folds toward 1 with one common tau."""
    r = np.asarray(day_after_return, dtype=float)
    return 1.0 + (np.asarray(end_folds) - 1.0) * np.exp(-r / tau)


# ---------------------------------------------------------------------------
# A-variant definitions
# ---------------------------------------------------------------------------
# Actual exposure loading time constants from the same recovery fit:
#   perfusion 1.95 d, PVS 3.15 d, ventricle 5.76 d.
# The C version borrows these for the exposure-phase relaxation; unlike A it
# does not borrow the post-HDT recovery constants.
LOADING_TAUS = (1.95, 5.76)
LOADING_INTERMEDIATE = 3.15
C_VARIANTS = {
    "C_primary": dict(kind="two", taus=(1.95, 5.76), bounds=(-2.0, 2.0)),
    "C_fastmid": dict(kind="two", taus=(1.95, 3.15), bounds=(-2.0, 2.0)),
    "C_midslow": dict(kind="two", taus=(3.15, 5.76), bounds=(-2.0, 2.0)),
    "C_swap": dict(kind="two", taus=(5.76, 1.95), bounds=(-2.0, 2.0)),
    "C_uniform195": dict(kind="single", tau=1.95),
    "C_uniform315": dict(kind="single", tau=3.15),
    "C_uniform576": dict(kind="single", tau=5.76),
    "C_common_tau": dict(kind="common"),
    "C_positive": dict(kind="two", taus=(1.95, 5.76), bounds=(0.0, 2.0)),
}

A_VARIANTS = {
    "A_primary": dict(kind="two", taus=(5.13, 12.98), bounds=(-2.0, 2.0)),
    "A_swap": dict(kind="two", taus=(12.98, 5.13), bounds=(-2.0, 2.0)),
    "A_fastmid": dict(kind="two", taus=(5.13, 5.76), bounds=(-2.0, 2.0)),
    "A_midslow": dict(kind="two", taus=(5.76, 12.98), bounds=(-2.0, 2.0)),
    "A_uniform513": dict(kind="single", tau=5.13),
    "A_uniform576": dict(kind="single", tau=5.76),
    "A_uniform1298": dict(kind="single", tau=12.98),
    "A_common_tau": dict(kind="common"),
    "A_positive": dict(kind="two", taus=(5.13, 12.98), bounds=(0.0, 2.0)),
    # Heuristic single-timescale assignments (not endorsed as a mechanism).
    "A_assign_endpoint": dict(kind="assigned", taus=(5.76, 5.13, 12.98)),
    "A_assign_swap": dict(kind="assigned", taus=(5.76, 12.98, 5.13)),
}


def fit_A_variant(anchors: np.ndarray, variant: str):
    spec = A_VARIANTS[variant]
    kind = spec["kind"]
    if kind == "two":
        coefs = fit_two_exponential(anchors, spec["taus"], spec["bounds"])
        return {"coefs": coefs, "taus": spec["taus"], "tau_common": None,
                "kind": "two"}
    if kind == "single":
        amps = fit_single_exponential(anchors, spec["tau"])
        return {"coefs": amps, "taus": (spec["tau"],), "tau_common": None,
                "kind": "single"}
    if kind == "common":
        tau, amps = fit_common_tau(anchors)
        return {"coefs": amps, "taus": (), "tau_common": tau,
                "kind": "common"}
    if kind == "assigned":
        taus = tuple(spec["taus"])
        amps = []
        for j in range(3):
            x = 1.0 - np.exp(-ANCHOR_TIMES / taus[j])
            y = anchors[:, j] - 1.0
            amps.append(float(x @ y / (x @ x)))
        return {"coefs": np.asarray(amps), "taus": taus, "tau_common": None,
                "kind": "assigned"}
    raise ValueError(variant)


def A_fold_at(day, fit):
    if fit["kind"] == "two":
        return two_exp_at(day, fit["coefs"], fit["taus"])
    if fit["kind"] == "single":
        return single_exp_at(day, fit["coefs"], fit["taus"][0])
    if fit["kind"] == "common":
        return single_exp_at(day, fit["coefs"], fit["tau_common"])
    if fit["kind"] == "assigned":
        t = np.atleast_1d(np.asarray(day, dtype=float))
        out = np.empty((len(t), 3))
        for j in range(3):
            out[:, j] = 1.0 + fit["coefs"][j] * (1.0 - np.exp(-t / fit["taus"][j]))
        return out[0] if np.ndim(day) == 0 else out
    raise ValueError(fit["kind"])


def fit_C_variant(anchors: np.ndarray, variant: str):
    spec = C_VARIANTS[variant]
    kind = spec["kind"]
    if kind == "two":
        coefs = fit_two_exponential(anchors, spec["taus"], spec["bounds"])
        return {"coefs": coefs, "taus": spec["taus"], "tau_common": None,
                "kind": "two"}
    if kind == "single":
        amps = fit_single_exponential(anchors, spec["tau"])
        return {"coefs": amps, "taus": (spec["tau"],), "tau_common": None,
                "kind": "single"}
    if kind == "common":
        tau, amps = fit_common_tau(anchors)
        return {"coefs": amps, "taus": (), "tau_common": tau,
                "kind": "common"}
    raise ValueError(variant)


def C_fold_at(day, fit):
    if fit["kind"] == "two":
        return two_exp_at(day, fit["coefs"], fit["taus"])
    if fit["kind"] == "single":
        return single_exp_at(day, fit["coefs"], fit["taus"][0])
    if fit["kind"] == "common":
        return single_exp_at(day, fit["coefs"], fit["tau_common"])
    raise ValueError(fit["kind"])


# ---------------------------------------------------------------------------
# NVC mapping and readouts
# ---------------------------------------------------------------------------
def make_nvc_p(model: str, alpha_scale: float, d_scale: float,
               t12_clearance_scale: float, mapping: str = "rdc"):
    """Build the model parameter vector for a chosen T1/2 mapping.

    mapping:
      rdc       T1/2 -> Rdc (perivascular K+ clearance), primary
      diffusion T1/2 -> epsilon (bath/diffusion clearance)
      both      both
      none      alpha and D* only
    """
    mod = MODEL_MODULES[model]
    mp = mod.make_p
    if mapping == "rdc":
        return mp(alpha_scale, d_scale, t12_clearance_scale)
    if mapping == "diffusion":
        p = mp(alpha_scale, d_scale, 1.0)
        p[2] = p[2] * t12_clearance_scale
        p[3] = 1.0
        return p
    if mapping == "both":
        p = mp(alpha_scale, d_scale, t12_clearance_scale)
        p[2] = p[2] * t12_clearance_scale
        return p
    if mapping == "none":
        return mp(alpha_scale, d_scale, 1.0)
    raise ValueError(mapping)


def nvc_condition(model: str, alpha_scale: float, d_scale: float,
                  t12_half_fold: float, mapping: str = "rdc") -> dict:
    """Run one quasi-static NVC condition and return raw readouts."""
    t12_clear = 1.0 / float(t12_half_fold)
    p = make_nvc_p(model, float(alpha_scale), float(d_scale), t12_clear, mapping)
    mod = MODEL_MODULES[model]
    rec, _ = mod.simulate(p)
    sm = mod.steady_metrics(rec)
    ch = mod.challenge(p)
    return {
        "K_P": float(sm["K_P"]),
        "diameter": 2.0 * float(sm["R"]),
        "amplitude": 2.0 * (float(ch["challenge_peakR"]) - float(ch["R_pre"])),
        "recovery_KP_s": float(ch["recovery_KP_halftime_s"]),
        "recovery_R_s": float(ch["recovery_R_halftime_s"]),
        "challenge_peakR": float(ch["challenge_peakR"]),
        "challenge_R_pre": float(ch["R_pre"]),
        "K_P_pre": float(ch["K_P_pre"]),
    }


def control_metrics(model: str) -> dict:
    """Control (all folds = 1) metric vector for one model."""
    return nvc_condition(model, 1.0, 1.0, 1.0, mapping="rdc")


def percent_vs_control(m: dict, c: dict) -> dict:
    return {
        "diameter_pct": 100.0 * (m["diameter"] / c["diameter"] - 1.0),
        "amplitude_pct": 100.0 * (m["amplitude"] / c["amplitude"] - 1.0),
        "kp_recovery_pct": 100.0 * (m["recovery_KP_s"] / c["recovery_KP_s"] - 1.0),
    }


# ---------------------------------------------------------------------------
# Monte-Carlo sampling of the Luo anchors (group means, N = 6)
# ---------------------------------------------------------------------------
def draw_anchor_folds(rng: np.random.Generator, n_draws: int) -> np.ndarray:
    """Parametric sampling of time-matched group means.

    Draws CON and HU group means from N(mean, SD/sqrt(6)) independently for
    alpha, D*, and T1/2 at each of 3/7/14 d.  Returns (n_draws, 3 times, 3 params).
    This is a measurement-sampling band, not an individual-level posterior.
    """
    out = np.empty((n_draws, 3, 3))
    for i, d in enumerate((3, 7, 14)):
        hu = ecsdata.GROUPS[f"HU-{d}"]
        con = ecsdata.GROUPS[f"CON-{d}"]
        n = 6.0
        for k in range(n_draws):
            a_h = rng.normal(hu["alpha"], hu["alpha_sd"] / np.sqrt(n))
            a_c = rng.normal(con["alpha"], con["alpha_sd"] / np.sqrt(n))
            d_h = rng.normal(hu["Dstar"], hu["Dstar_sd"] / np.sqrt(n))
            d_c = rng.normal(con["Dstar"], con["Dstar_sd"] / np.sqrt(n))
            t_h = rng.normal(hu["T12"], hu["T12_sd"] / np.sqrt(n))
            t_c = rng.normal(con["T12"], con["T12_sd"] / np.sqrt(n))
            # Reflecting at zero is unnecessary in these data (SD << mean);
            # clip only as a numerical guard.
            a_h, a_c = max(a_h, 1.0), max(a_c, 1.0)
            d_h, d_c = max(d_h, 0.01), max(d_c, 0.01)
            t_h, t_c = max(t_h, 0.01), max(t_c, 0.01)
            out[k, i, 0] = ecsdata.alpha_fold(a_h, a_c)
            out[k, i, 1] = d_h / d_c
            out[k, i, 2] = t_h / t_c
    return out


def max_abs_fold_difference_at(days, coef_a, taus_a, coef_b, taus_b) -> float:
    """Diagnostic for the fast/slow label-swap invariance."""
    t = np.asarray(days, dtype=float)
    a = np.empty((len(t), 3))
    b = np.empty((len(t), 3))
    for j in range(3):
        a[:, j] = 1.0 + (coef_a[j, 0] * (1.0 - np.exp(-t / taus_a[0])) +
                         coef_a[j, 1] * (1.0 - np.exp(-t / taus_a[1])))
        b[:, j] = 1.0 + (coef_b[j, 0] * (1.0 - np.exp(-t / taus_b[0])) +
                         coef_b[j, 1] * (1.0 - np.exp(-t / taus_b[1])))
    return float(np.max(np.abs(a - b)))
