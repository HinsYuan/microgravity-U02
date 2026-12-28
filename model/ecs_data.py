"""Measured hippocampal ECS parameters from Luo et al. (2024), Table 1.

Means +/- SD, N = 6 rats per group.  alpha is the ECS volume fraction
(%), lambda the tortuosity, D* the effective diffusion coefficient
(1e-4 mm^2/s), and T1/2 the tracer clearance half-life (min).
"""
import numpy as np

GROUPS = {
    "CON-3":  {"alpha": 17.683, "alpha_sd": 0.034, "lam": 1.674, "lam_sd": 0.004,
               "Dstar": 3.781, "Dstar_sd": 0.020, "T12": 46.691, "T12_sd": 1.338},
    "CON-7":  {"alpha": 17.620, "alpha_sd": 0.049, "lam": 1.687, "lam_sd": 0.011,
               "Dstar": 3.727, "Dstar_sd": 0.048, "T12": 46.102, "T12_sd": 0.892},
    "CON-14": {"alpha": 17.657, "alpha_sd": 0.017, "lam": 1.679, "lam_sd": 0.003,
               "Dstar": 3.760, "Dstar_sd": 0.013, "T12": 45.472, "T12_sd": 0.247},
    "HU-3":   {"alpha": 17.961, "alpha_sd": 0.126, "lam": 1.616, "lam_sd": 0.025,
               "Dstar": 4.059, "Dstar_sd": 0.123, "T12": 42.738, "T12_sd": 1.031},
    "HU-7":   {"alpha": 18.164, "alpha_sd": 0.270, "lam": 1.580, "lam_sd": 0.048,
               "Dstar": 4.258, "Dstar_sd": 0.263, "T12": 54.110, "T12_sd": 1.122},
    "HU-14":  {"alpha": 17.931, "alpha_sd": 0.225, "lam": 1.623, "lam_sd": 0.042,
               "Dstar": 4.047, "Dstar_sd": 0.207, "T12": 49.893, "T12_sd": 1.368},
}

# Free-medium diffusion coefficient implied by D* = D / lambda^2 in Table 1.
D_FREE = float(np.mean([g["Dstar"] * g["lam"] ** 2 for g in GROUPS.values()])) * 1e-4


def alpha_fold(alpha, alpha_ref):
    """Fold change in the intracellular-to-ECS volume ratio."""
    a = alpha / 100.0
    a0 = alpha_ref / 100.0
    return ((1.0 - a) / a) / ((1.0 - a0) / a0)


def diffusion_fold(Dstar):
    """Fold change in effective diffusion relative to the reference."""
    return Dstar / DSTAR_REF


def clearance_fold(T12):
    """Fold change in first-order clearance rate (k = ln2/T1/2)."""
    return T12_REF / T12


# Pooled control means, used only as a common reference for absolute mapping.
_CON = [GROUPS[k] for k in ("CON-3", "CON-7", "CON-14")]
ALPHA_REF = float(np.mean([g["alpha"] for g in _CON]))
DSTAR_REF = float(np.mean([g["Dstar"] for g in _CON]))
T12_REF = float(np.mean([g["T12"] for g in _CON]))


def matched_folds(hu_key, con_key):
    """Fold changes of an HU group relative to its time-matched control."""
    hu = GROUPS[hu_key]; con = GROUPS[con_key]
    return {
        "alpha": alpha_fold(hu["alpha"], con["alpha"]),
        "Dstar": hu["Dstar"] / con["Dstar"],
        "T12": con["T12"] / hu["T12"],
    }
