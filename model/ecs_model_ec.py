"""NVC model wrapper with the endothelial Kir2.1 module (27 states)."""
import numpy as np
from nvc_core_ec import integrate

# state indices (first 26 identical to the 26-state model)
V_N, n, h, K_o, Na_N, Ca, K_A, Na_A, V_A, K_N, Na_o, Cl_o, Cl_N = range(13)
Ca_A, IP_3, q, K_P, n_BK, EET, V_SMC, SMC_nK, Ca_SMC = range(13, 22)
Mp, AMp, AM, R, V_EC = range(22, 27)

STATE = np.array([-50.0, 0.08553, 0.96859, 7.8, 15.5, 0.0, 100.0, 12.0, -80.0,
                  140.0, 144.0, 130.0, 6.0, 0.2, 0.2, 0.8, 4.0, 0.07, 1.0,
                  -45.0, 0.5, 0.2, 0.25, 0.25, 0.25, 7.5, -70.0])

PHI_37C = 2.3 ** (0.2 * (37.0 - 23.0))
PHI_CODE = 3.0


def make_p(alpha_scale=1.0, D_scale=1.0, T12_scale=1.0,
           phi=PHI_37C, kp_clamp=0.0,
           k_V=0.5, g_EC=145.0, ec_kp_scale=1.0, smc_kp_scale=0.0,
           couple=1.0, logbase=0.0, smc_vm_scale=0.3, g_ec_bg=0.054):
    """Build the 12-element EC-model parameter vector.

    Defaults are the paper-faithful EC module: Eq. (23) uses EC Kir (not SMC
    Kir) in the PVS K+ equation, EC and SMC are voltage-coupled, and the EC
    Kir reversal uses the natural-log form of Eq. (26).
    The 26-state limit is obtained with ec_kp_scale=0, smc_kp_scale=1,
    couple=0.
    """
    return np.array([7.0 * alpha_scale, 3.0 * alpha_scale,
                     1.2 * D_scale, 1.0 * T12_scale, phi, kp_clamp,
                     k_V, g_EC, ec_kp_scale, smc_kp_scale, couple, logbase,
                     smc_vm_scale, g_ec_bg])


def simulate(p, transient_ms=16000.0, main_ms=32000.0,
             sample_every=1000, dt=0.02, substeps=25):
    rec0, x = integrate(STATE, p, transient_ms, dt, substeps, 32000)
    rec, x = integrate(x, p, main_ms, dt, substeps, sample_every)
    return rec, x


def steady_metrics(rec, window_ms=32000.0,
                   sample_every=1000, dt=0.02, substeps=25):
    outer_ms = dt * substeps
    t = np.arange(rec.shape[0]) * outer_ms * sample_every
    total = t[-1]
    keep = t >= (total - window_ms)
    r = rec[keep]
    return {
        "K_P": float(np.mean(r[:, K_P])),
        "K_P_sd": float(np.std(r[:, K_P])),
        "R": float(np.mean(r[:, R])),
        "R_sd": float(np.std(r[:, R])),
        "K_o": float(np.mean(r[:, K_o])),
        "Ca_A": float(np.mean(r[:, Ca_A])),
        "EET": float(np.mean(r[:, EET])),
        "Ca_SMC": float(np.mean(r[:, Ca_SMC])),
        "V_N_mean": float(np.mean(r[:, V_N])),
        "V_EC": float(np.mean(r[:, V_EC])),
        "active_frac": float(np.mean(r[:, V_N] > -25.0)),
    }


def challenge(p, transient_ms=16000.0, main_ms=32000.0,
              kp_target=10.0, clamp_ms=18000.0, release_ms=30000.0):
    rec, x = simulate(p, transient_ms, main_ms, sample_every=1000)
    baseline = steady_metrics(rec, 32000.0)
    R_pre = float(x[R]); K_P_pre = float(x[K_P])
    x = x.copy(); x[K_P] = kp_target
    pc = p.copy(); pc[5] = 1.0
    rec_c, x_c = integrate(x, pc, clamp_ms, 0.02, 25, 100)
    rec_r, x_r = integrate(x_c, p, release_ms, 0.02, 25, 100)
    tr = np.arange(rec_r.shape[0]) * 0.05
    r_series = rec_r[:, R]
    kp_series = rec_r[:, K_P]
    kp0 = kp_series[0]
    target = baseline["K_P"]
    half = target + (kp0 - target) * 0.5
    idx = np.where(kp_series <= half)[0]
    kp_halftime = float(tr[idx[0]]) if len(idx) else float("nan")
    peak = float(np.max(rec_c[:, R]))
    target_r = baseline["R"]
    half_r = target_r + (peak - target_r) * 0.5
    idxr = np.where(r_series <= half_r)[0]
    r_halftime = float(tr[idxr[0]]) if len(idxr) else float("nan")
    return {
        **baseline,
        "challenge_peakR": float(np.max(rec_c[:, R])),
        "challenge_meanR": float(np.mean(rec_c[:, R])),
        "challenge_AUC_R": float(np.trapezoid(rec_c[:, R] - R_pre, dx=0.05)),
        "recovery_KP_halftime_s": kp_halftime,
        "recovery_R_halftime_s": r_halftime,
        "final_KP": float(kp_series[-1]),
        "final_R": float(r_series[-1]),
        "R_pre": R_pre, "K_P_pre": K_P_pre,
        "rec_clamp": rec_c,
        "rec_release": rec_r,
    }
