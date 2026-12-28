"""27-state NVC model with the endothelial Kir2.1 module.

This file extends the 26-state NVC_DY port with an endothelial cell (EC)
state and the EC Kir2.1 current described in Yuan et al. (2024),
Eqs. (24)-(26).  It retains the four ECS parameter knobs of nvc_core.py
and adds:

    p[6]  : k_V              EC-SMC voltage coupling strength
    p[7]  : g_EC_Kir0        EC Kir2.1 conductance (pS)
    p[8]  : ec_kp_scale      weight of I_EC.Kir in the PVS K+ equation
    p[9]  : smc_kp_scale     weight of I_SMC.Kir in the PVS K+ equation
    p[10] : couple_flag      1 = include EC-SMC coupling in both voltage equations
    p[11] : logbase_flag     0 = V_EC.Kir = 17 ln(K_P) - 130 (paper Eq. 26)
                             1 = V_EC.Kir = 17 log10(K_P) - 130 (code convention)
    p[12] : smc_vm_scale     weight of I_SMC.Kir in the SMC voltage equation
                             (0.3 in the original NVC_DY code)
    p[13] : g_EC_bg          EC nonspecific background conductance (pS);
                             0.054 pS in the paper Table 4

p[0..5] are unchanged: beta, beta_A, epsilon, Rdc, phi, KP_clamp.

The initial 26-state model is reproduced exactly when
ec_kp_scale=0, smc_kp_scale=1, couple_flag=0 (the EC state is then passive).

Numerical-domain guards: (1) the Kir2.1 B-gate uses log(bv1 - K_P), which is
singular at K_P = 28 mM; above 28 mM the gate is closed (the continuous limit
from below); and (2) log/sqrt arguments are floored to avoid NaN if an extreme
sample is integrated.  Both guards are inactive in the physiological range.
"""
import math
import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def rhs(x, p):
    V_N = x[0]; n = x[1]; h = x[2]; K_o = x[3]; Na_N = x[4]; Ca = x[5]
    K_A = x[6]; Na_A = x[7]; V_A = x[8]; K_N = x[9]; Na_o = x[10]
    Cl_o = x[11]; Cl_N = x[12]; Ca_A = x[13]; IP_3 = x[14]; q = x[15]
    K_P = x[16]; n_BK = x[17]; EET = x[18]; V_SMC = x[19]
    SMC_nK = x[20]; Ca_SMC = x[21]; Mp = x[22]; AMp = x[23]
    AM = x[24]; R = x[25]; V_EC = x[26]

    # neuron / ECS
    C_N = 1.0; g_Na = 100.0; g_NaL = 0.0175; g_K = 40.0; g_KL = 0.05
    g_AHP = 0.01; g_ClL = 0.05; g_Ca = 0.1
    E_Cl = 26.64 * math.log(6.0 / 130.0); E_Ca = 120.0
    gamma = 0.044494542; tau = 1e3
    beta = p[0]; beta_A = p[1]; epsilon = p[2]; Rdc = p[3]
    phi = p[4]; kp_clamp = p[5]
    rho = 1.25; K_bath = 8.0

    alpha_n = 0.01 * (V_N + 34.0) / (1.0 - math.exp(-0.1 * (V_N + 34.0)))
    beta_n = 0.125 * math.exp(-(V_N + 44.0) / 80.0)
    alpha_m = 0.1 * (V_N + 30.0) / (1.0 - math.exp(-0.1 * (V_N + 30.0)))
    beta_m = 4.0 * math.exp(-(V_N + 55.0) / 18.0)
    alpha_h = 0.07 * math.exp(-(V_N + 44.0) / 20.0)
    beta_h = 1.0 / (1.0 + math.exp(-0.1 * (V_N + 14.0)))

    m_inf = alpha_m / (alpha_m + beta_m)
    E_K = 26.64 * math.log(K_o / K_N)
    E_Na = 26.64 * math.log(Na_o / Na_N)

    I_Na = g_Na * (m_inf ** 3) * h * (V_N - E_Na) + g_NaL * (V_N - E_Na)
    I_K = (g_K * n ** 4 + g_AHP * Ca / (1.0 + Ca)) * (V_N - E_K) + g_KL * (V_N - E_K)
    I_Cl = g_ClL * (V_N - E_Cl)
    I_pump = (rho / (1.0 + math.exp((25.0 - Na_N) / 3.0))) * (1.0 / (1.0 + math.exp(5.5 - K_o)))

    if Ca_A > 0.19769:
        I_astro = 2.11 * math.log(1000.0 * Ca_A - 196.69)
    else:
        I_astro = 0.0

    Ukcc2 = 0.3; Unkcc1 = 4.0
    fKo = 1.0 / (1.0 + math.exp((16.0 - K_o) / 1.0))
    FKCC2 = Ukcc2 * math.log((K_N * Cl_N) / (K_o * Cl_o))
    FNKCC1 = Unkcc1 * fKo * (math.log((K_N * Cl_N) / (K_o * Cl_o)) +
                             math.log((Na_N * Cl_N) / (Na_o * Cl_o)))
    I_diff = epsilon * (K_o - K_bath)

    # astrocyte calcium
    m_ainf = IP_3 / (IP_3 + 0.13)
    n_ainf = Ca_A / (Ca_A + 0.08234)
    alpha_q = 0.2 * 1.049 * (IP_3 + 0.13) / (IP_3 + 0.9434)
    beta_q = 0.2 * Ca_A
    J_channel = -0.185 * 6.0 * (m_ainf ** 3) * (n_ainf ** 3) * (q ** 3) * (Ca_A - (2.0 - Ca_A) / 0.185)
    J_pump = -0.9 * Ca_A ** 2 / (0.01 + Ca_A ** 2)
    J_Leak = 0.185 * 0.11 * ((2.0 - Ca_A) / 0.185 - Ca_A)

    C_A = 75.0; g_lA = 0.17; V_lA = -70.0
    I_lA = g_lA * (V_A - V_lA)
    gamma_A = 0.1036
    I_pump_A = (1.0 / 3.0) * (rho / (1.0 + math.exp((25.0 - Na_A) / 3.0))) * (1.0 / (1.0 + math.exp(5.5 - K_o)))
    g_kir = 45.0
    E_kir = 26.64 * math.log(K_o / K_A)
    I_kir = g_kir * math.sqrt(max(K_o, 1e-12)) * (V_A - E_kir)

    I_BK = 225.6 * n_BK * (V_A + 95.0)
    V_3BK = -4.0 * math.tanh((Ca_A - 400.0) / 150.0) - 15.0
    n_inf_BK = 0.5 * (1.0 + math.tanh((V_A + 2.0 * EET - V_3BK) / 14.5))

    # SMC
    C_SMC = 19.635; g_SMC_K = 251.33; V_SMC_K = -80.0
    g_SMC_L = 62.832; V_SMC_L = -49.0
    g_SMC_Kir0 = 145.0; V_SMC_Kir1 = 17.0; V_SMC_Kir2 = 130.0
    I_SMC_K = g_SMC_K * SMC_nK * (V_SMC - V_SMC_K)
    I_SMC_L = g_SMC_L * (V_SMC - V_SMC_L)
    K_P_safe = max(K_P, 1e-9)
    g_SMC_Kir = g_SMC_Kir0 * math.sqrt(K_P_safe)
    V_SMC_Kir = V_SMC_Kir1 * math.log10(K_P_safe) - V_SMC_Kir2
    alpha_Kir = -10.0; a_v1 = 25.0; a_v2 = 50.0
    beta_Kir = -11.0; b_v1 = 28.0; b_v2 = 27.0; b_v3 = 50.0
    SMC_KirK_A = 1.0 / (1.0 + math.exp(alpha_Kir * math.log(K_P_safe) + a_v1) / a_v2)
    if K_P < b_v1 - 1e-9:
        SMC_KirK_B = 1.0 / (1.0 + math.exp(beta_Kir * math.log(b_v1 - K_P) + b_v2) / b_v3)
    else:
        SMC_KirK_B = 0.0
    SMC_KirK = SMC_KirK_A * SMC_KirK_B
    I_SMC_Kir = g_SMC_Kir * SMC_KirK * (V_SMC - V_SMC_Kir)

    # endothelial cell (paper Eqs. 24-26); the dual gate is the same as Kir2.1
    k_V = p[6]; g_EC_Kir0 = p[7]; ec_kp_scale = p[8]; smc_kp_scale = p[9]
    couple = p[10]; logbase = p[11]; smc_vm_scale = p[12]; g_EC_bg = p[13]
    C_EC = 8.0; G_bg = g_EC_bg; E_bg = -30.0
    g_EC_Kir = g_EC_Kir0 * math.sqrt(K_P_safe)
    if logbase > 0.5:
        V_EC_Kir = 17.0 * math.log10(K_P_safe) - 130.0
    else:
        V_EC_Kir = 17.0 * math.log(K_P_safe) - 130.0
    M_EC_Kir = SMC_KirK
    I_EC_Kir = g_EC_Kir * M_EC_Kir * (V_EC - V_EC_Kir)
    I_EC_bg = G_bg * (V_EC - E_bg)

    phi_n = 2.664; Ca3 = 400.0; Ca4 = 150.0; v4 = 14.5; v5 = 8.0; v6 = -15.0
    v3 = -v5 / 2.0 * math.tanh((Ca_SMC - Ca3) / Ca4) + v6
    n_inf = 0.5 * (1.0 + math.tanh((V_SMC - v3) / v4))
    lambda_n = phi_n * math.cosh((V_SMC - v3) / (2.0 * v4))
    g_SMC_Ca = 157.0; V_SMC_Ca = 80.0; v2 = 25.0
    m_SMC_inf = 0.5 * (1.0 + math.tanh((V_SMC - v3) / v2))
    I_SMC_Ca = g_SMC_Ca * m_SMC_inf * (V_SMC - V_SMC_Ca)

    K_d = 1e3; B_T = 1e5; alpha_c = 4.3987; k_Ca = 135.67537
    rho_ca = (K_d + Ca_SMC) ** 2 / ((K_d + Ca_SMC) ** 2 + K_d * B_T)

    K1_c = 17.0 * (0.002 * Ca_SMC) ** 3
    K6_c = K1_c
    F_r = AMp + AM
    r0 = 7.0
    E_r = 6.6 + 16.7 * F_r
    R0_r = r0 + F_r * r0 * (-0.4)
    h_r = -R + math.sqrt(max(R ** 2 + 2.0 * r0 * 3.0 * 0.75 + (3.0 * 0.75) ** 2, 1e-12))

    # derivatives
    dV_N = (1.0 / C_N) * (-I_Na - I_K - I_Cl + I_astro)
    dn = phi * (alpha_n * (1.0 - n) - beta_n * n)
    dh = phi * (alpha_h * (1.0 - h) - beta_h * h)
    dK_o = (1.0 / tau) * (gamma * beta * I_K - 2.0 * beta * I_pump - 2.0 * beta_A * I_pump_A
                          + I_kir - I_diff + FKCC2 * beta - FNKCC1 * beta)
    dNa_N = (1.0 / tau) * (-gamma * I_Na - 3.0 * I_pump + 0.006)
    dCa = -0.002 * g_Ca * (V_N - E_Ca) / (1.0 + math.exp(-(V_N + 25.0) / 2.5)) - Ca / 80.0
    dK_A = (1.0 / tau) * (-gamma_A * I_kir + 2.0 * I_pump_A - 0.05 * (K_A - 100.0))
    dNa_A = (1.0 / tau) * (0.016 - 3.0 * I_pump_A + FNKCC1 * beta)
    dV_A = (1.0 / C_A) * (-I_kir - I_lA - I_pump_A)
    dK_N = (1.0 / tau) * (-gamma * I_K + 2.0 * I_pump - 0.05 * (K_N - 140.0) - FKCC2 + FNKCC1)
    dNa_o = (1.0 / tau) * (gamma * beta * I_Na + 3.0 * beta * I_pump + 3.0 * beta_A * I_pump_A - FNKCC1 * beta)
    dCl_o = (1.0 / tau) * (-gamma * beta * I_Cl + FKCC2 * beta - 2.0 * FNKCC1 * beta)
    dCl_N = (1.0 / tau) * (gamma * I_Cl - FKCC2 + 2.0 * FNKCC1)
    dCa_A = 0.001 * (J_channel + J_pump + J_Leak)
    dIP_3 = 0.001 * ((0.16 - IP_3) * 0.14 + (1.0 if V_N > -25.0 else 0.0) * 0.8)
    dq = 0.001 * (alpha_q * (1.0 - q) - beta_q * q)
    dK_P = (1.0 / tau) * (I_BK / (C_A * 1970.0 * 3.2e-5)
                          + smc_kp_scale * I_SMC_Kir / (C_SMC * 1970.0)
                          + ec_kp_scale * I_EC_Kir / (C_EC * 1970.0)
                          - Rdc * (K_P - 5.0))
    if kp_clamp > 0.5:
        dK_P = 0.0
    dn_BK = (1.0 / tau) * (2.664 * math.cosh((V_A - V_3BK) / (2.0 * 14.5))) * (n_inf_BK - n_BK)
    dEET = (1.0 / tau) * (68.0 * Ca_A - 1.0 * EET)
    dV_SMC = 1.0 / C_SMC * (-8.0 * I_SMC_L - 1.0 * I_SMC_K - I_SMC_Ca - smc_vm_scale * I_SMC_Kir)
    if couple > 0.5:
        dV_SMC -= k_V * (V_SMC - V_EC)
    dV_EC = (1.0 / C_EC) * (-I_EC_bg - I_EC_Kir)
    if couple > 0.5:
        dV_EC -= k_V * (V_EC - V_SMC)
    dSMC_nK = lambda_n * (n_inf - SMC_nK)
    dCa_SMC = rho_ca * (-100.0 * I_SMC_Ca / (2.0 * alpha_c) - k_Ca * Ca_SMC + 0.3 * Ca_SMC ** 2)
    dMp = 0.1 * AMp + K1_c * (1.0 - Mp - AM - AMp) - (0.5 + 0.4) * Mp
    dAMp = 0.4 * Mp + K6_c * AM - (0.1 + 0.5) * AMp
    dAM = 0.5 * AMp - (0.1 + K6_c) * AM
    dR = r0 * ((0.44 / h_r - E_r / R0_r) * R + 1.2 * E_r)

    out = np.empty(27)
    out[0] = dV_N; out[1] = dn; out[2] = dh; out[3] = dK_o; out[4] = dNa_N
    out[5] = dCa; out[6] = dK_A; out[7] = dNa_A; out[8] = dV_A; out[9] = dK_N
    out[10] = dNa_o; out[11] = dCl_o; out[12] = dCl_N; out[13] = dCa_A
    out[14] = dIP_3; out[15] = dq; out[16] = dK_P; out[17] = dn_BK
    out[18] = dEET; out[19] = dV_SMC; out[20] = dSMC_nK; out[21] = dCa_SMC
    out[22] = dMp; out[23] = dAMp; out[24] = dAM; out[25] = dR
    out[26] = dV_EC
    return out


@njit(cache=True)
def integrate(x0, p, duration_ms, dt=0.02, substeps=25, sample_every=1):
    """RK4 integration.

    Parameters
    ----------
    x0 : (27,) initial state
    p  : (14,) parameter vector (see module docstring)
    duration_ms : simulation duration in milliseconds
    dt : RK4 step in ms
    substeps : RK4 steps per outer (output) interval
    sample_every : record every N outer intervals

    Returns
    -------
    rec : (n_rec, 27) recorded states
    x   : final state
    """
    n_outer = int(round(duration_ms / (dt * substeps)))
    n_rec = n_outer // sample_every + 1
    rec = np.empty((n_rec, 27))
    x = x0.copy()
    rec[0] = x
    k1 = np.empty(27); k2 = np.empty(27); k3 = np.empty(27); k4 = np.empty(27)
    tmp = np.empty(27)
    idx = 1
    for step in range(n_outer):
        for _ in range(substeps):
            k1 = rhs(x, p)
            for i in range(27):
                tmp[i] = x[i] + 0.5 * dt * k1[i]
            k2 = rhs(tmp, p)
            for i in range(27):
                tmp[i] = x[i] + 0.5 * dt * k2[i]
            k3 = rhs(tmp, p)
            for i in range(27):
                tmp[i] = x[i] + dt * k3[i]
            k4 = rhs(tmp, p)
            for i in range(27):
                x[i] = x[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        if (step + 1) % sample_every == 0:
            rec[idx] = x
            idx += 1
    return rec, x
