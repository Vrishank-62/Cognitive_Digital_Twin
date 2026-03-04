"""
pkpd.py
PK/PD utility functions for one-compartment PK and Emax PD.
"""

import numpy as np

def ke_from_half_life(t_half_hours):
    """
    Convert half-life (hours) to elimination rate constant k_el (per hour).
    k_el = ln(2) / t_half
    """
    return np.log(2.0) / float(t_half_hours)

def concentration_one_compartment(t_hours, D_mg, Vd_L, ka=None, ke=None, use_first_order_absorption=False):
    """
    Compute concentration C(t) for a one-compartment model.
    If use_first_order_absorption is False, we use a simplified bolus model:
        C(t) = (D / Vd) * exp(-ke * t)
    If use_first_order_absorption True, you can provide ka (absorption rate) and ke.
    Note: units are arbitrary but consistent (mg, L, hours).
    """
    t = np.array(t_hours, dtype=float)
    if use_first_order_absorption:
        if ka is None or ke is None:
            raise ValueError("ka and ke must be provided for first-order absorption")
        # Full expression: (D*ka)/(Vd*(ka-ke))*(e^-ke*t - e^-ka*t)
        # handle ka == ke case numerically
        if abs(ka - ke) < 1e-8:
            # limit case where ka ~ ke
            return (D_mg / Vd_L) * (ka * t) * np.exp(-ke * t)
        else:
            return (D_mg * ka) / (Vd_L * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))
    else:
        if ke is None:
            raise ValueError("ke must be provided for bolus model")
        return (D_mg / Vd_L) * np.exp(-ke * t)

def emax_pd(C, E0, Emax, EC50):
    """
    Emax model: effect as a function of concentration C.
    E(C) = E0 + Emax * C / (EC50 + C)
    Returns effect value(s).
    """
    C = np.array(C, dtype=float)
    return E0 + (Emax * C) / (EC50 + C + 1e-12)

def generate_time_grid(hours=12, dt_min=1.0):
    """
    Return an array of time points in hours.
    dt_min: sampling interval in minutes (e.g., 1.0 -> 1 minute -> 1/60 hour)
    """
    dt = dt_min / 60.0
    N = int(np.ceil(hours / dt)) + 1
    return np.linspace(0, hours, N)
