"""
virtual_cohort.py
Virtual cohort generator with realistic physiological → PK → PD dependencies.
Designed for ML learnability of Emax and EC50.
"""

import numpy as np
import pandas as pd
from pkpd import ke_from_half_life, concentration_one_compartment, emax_pd, generate_time_grid
import os

# reproducibility
RNG = np.random.RandomState(42)

def sample_virtual_subjects(N=2000):
    subjects = []
    curves = {}

    # population means
    mean_age = 35.0
    mean_weight = 70.0
    mean_hr = 70.0
    mean_rmssd = 30.0
    mean_spo2 = 97.0

    # PK nominal params
    mean_Vd = 40.0
    mean_t_half = 4.0

    # PD nominal params
    mean_Emax = 12.0
    mean_EC50 = 1.0

    # define standard deviations (relative)
    sd_fraction = 0.20

    # time grid for simulation
    time_grid = generate_time_grid(hours=8, dt_min=1.0)

    for i in range(N):

        # ------------------------------------------
        # 1. SAMPLE BASELINE PHYSIOLOGY
        # ------------------------------------------
        age = RNG.normal(mean_age, mean_age * 0.25)
        weight = RNG.normal(mean_weight, mean_weight * 0.20)
        baseline_hr = RNG.normal(mean_hr, mean_hr * 0.20)
        rmssd = max(5.0, RNG.normal(mean_rmssd, mean_rmssd * 0.40))
        spo2 = np.clip(RNG.normal(mean_spo2, 1.5), 85, 100)

        # ------------------------------------------
        # 2. SAMPLE PK PARAMETERS (structure added)
        # ------------------------------------------
        # Vd depends slightly on weight
        Vd = mean_Vd + 0.5 * (weight - mean_weight) \
             + RNG.normal(0, mean_Vd * sd_fraction * 0.2)

        # t_half depends on age (older = slower clearance)
        t_half = mean_t_half + 0.03 * (age - mean_age) \
                 + RNG.normal(0, mean_t_half * sd_fraction * 0.2)

        t_half = max(0.5, float(t_half))
        Vd = max(5.0, float(Vd))
        ke = ke_from_half_life(t_half)

        # ------------------------------------------
        # 3. CREATE LATENT PD FACTORS (real structure!)
        # ------------------------------------------

        # Sensitivity → affects both Emax and EC50
        # higher HRV = higher Emax = lower EC50
        hr_factor = -(baseline_hr - mean_hr) * 0.015      # high HR reduces Emax
        rmssd_factor =  (rmssd - mean_rmssd) * 0.02       # high HRV increases Emax
        age_factor = -(age - mean_age) * 0.01             # older = weaker response
        metabolic_factor = -(ke - ke_from_half_life(mean_t_half)) * 2.0  # slower clearance boosts effect

        sensitivity = 1.0 + hr_factor + rmssd_factor + age_factor + metabolic_factor

        # ------------------------------------------
        # 4. DETERMINE PD PARAMETERS (learnable!)
        # ------------------------------------------

        # Emax increases with sensitivity
        Emax = mean_Emax * sensitivity + RNG.normal(0, 0.5)
        Emax = max(1.0, float(Emax))

        # EC50 inversely depends on sensitivity
        EC50 = mean_EC50 * (1.0 - 0.6*(sensitivity - 1.0)) + RNG.normal(0, 0.05)
        EC50 = max(0.05, float(EC50))

        # ------------------------------------------
        # 5. SIMULATE PK → PD CURVES
        # ------------------------------------------
        dose = 50.0
        C_t = concentration_one_compartment(
            time_grid, D_mg=dose, Vd_L=Vd, ke=ke, use_first_order_absorption=False
        )

        E_t = emax_pd(C_t, baseline_hr, Emax, EC50)

        # ------------------------------------------
        # 6. STORE SUBJECT
        # ------------------------------------------
        sid = f"virt_{i:05d}"

        subjects.append({
            "subject_id": sid,
            "age": age,
            "weight": weight,
            "baseline_hr": baseline_hr,
            "rmssd": rmssd,
            "spo2": spo2,
            "Vd": Vd,
            "t_half": t_half,
            "Emax": Emax,
            "EC50": EC50
        })

        curves[sid] = {
            "time_h": time_grid,
            "C_t": C_t,
            "E_t": E_t,
            "baseline_hr": baseline_hr
        }

    df = pd.DataFrame(subjects)
    return df, curves


def save_dataset(df, curves, out_dir="data", prefix="virtual_cohort"):
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f"{prefix}_subjects.csv"), index=False)

    # Save per-subject time-series
    for sid, info in curves.items():
        out = pd.DataFrame({
            "time_h": info["time_h"],
            "concentration": info["C_t"],
            "predicted_hr": info["E_t"],
            "baseline_hr": info["baseline_hr"]
        })
        out.to_csv(os.path.join(out_dir, f"{sid}_curve.csv"), index=False)


if __name__ == "__main__":
    print("Generating improved virtual cohort (N=2000)...")
    df, curves = sample_virtual_subjects(N=2000)
    save_dataset(df, curves)
    print("Saved improved virtual cohort to data/")
