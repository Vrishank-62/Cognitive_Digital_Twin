"""
personalized_simulation.py
Final corrected version with automatic model checking.

This script:
• Loads ECG baseline features
• Loads ML models (RF for Emax & EC50)
• Ensures models are valid (RandomForestRegressor not dict)
• Simulates PK/PD and plots personalized vs population HR curves
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from pkpd import concentration_one_compartment, emax_pd, ke_from_half_life, generate_time_grid

# -------------------------
# USER CONFIGURATION
# -------------------------
FEATURES_CSV = "ecg_features.csv"
MODEL_DIR = "models"
OUT_PLOT = "personalized_prediction.png"
OUT_CSV = "personalized_results.csv"

# PK MODEL SETTINGS
DOSE = 80.0
Vd = 30.0
T_HALF = 2.0
POP_Emax = 25.0
POP_EC50 = 0.8
SIM_HOURS = 8
DT_MIN = 1.0

# -------------------------
# LOAD BASELINE FEATURES
# -------------------------
if not os.path.exists(FEATURES_CSV):
    raise FileNotFoundError("ecg_features.csv missing. Run ecg_processing.py first.")

df = pd.read_csv(FEATURES_CSV)
df = df.dropna(subset=["Mean_HR_bpm"])
baseline = df.iloc[-1]

mean_hr = float(baseline["Mean_HR_bpm"])
rmssd = float(baseline["RMSSD_ms"])
sdnn = float(baseline["SDNN_ms"])

print("\nLoaded baseline features:")
print(f"  HR={mean_hr:.2f}, RMSSD={rmssd:.2f}, SDNN={sdnn:.2f}\n")

# -------------------------
# LOAD ML MODELS
# -------------------------
emax_path = os.path.join(MODEL_DIR, "rf_emax.joblib")
ec50_path = os.path.join(MODEL_DIR, "rf_ec50.joblib")
cols_path = os.path.join(MODEL_DIR, "feature_cols.joblib")

if not os.path.exists(emax_path) or not os.path.exists(ec50_path):
    raise FileNotFoundError("❌ Model files missing. Run train_model.py")

emax_model = joblib.load(emax_path)
ec50_model = joblib.load(ec50_path)

# -------------------------
# DEBUG: VALIDATE MODEL TYPES
# -------------------------
print("Checking model objects...")

def unwrap_model(m):
    """Support old saved structure {'model': model}"""
    if isinstance(m, dict):
        if "model" in m:
            print("⚠ Model wrapped in dict — unwrapping it.")
            return m["model"]
        else:
            raise ValueError("❌ Model file contains a dict but no 'model' key!")
    return m

emax_model = unwrap_model(emax_model)
ec50_model = unwrap_model(ec50_model)

print("  Emax model type:", type(emax_model))
print("  EC50 model type:", type(ec50_model))

# -------------------------
# LOAD FEATURE ORDER
# -------------------------
if os.path.exists(cols_path):
    feat_cols = joblib.load(cols_path)
else:
    feat_cols = ["age", "weight", "baseline_hr", "rmssd", "spo2"]

print("\nUsing feature columns:", feat_cols)

# -------------------------
# BUILD FEATURE VECTOR
# -------------------------
feat_map = {}

for col in feat_cols:
    key = col.lower()

    if key in ["baseline_hr", "mean_hr", "mean_hr_bpm"]:
        feat_map[col] = mean_hr
    elif "rmssd" in key:
        feat_map[col] = rmssd
    elif "sdnn" in key:
        feat_map[col] = sdnn
    elif key == "age":
        feat_map[col] = 25.0
    elif key == "weight":
        feat_map[col] = 70.0
    elif key == "spo2":
        feat_map[col] = 98.0
    else:
        feat_map[col] = 0.0  # safe default

X = np.array([feat_map[c] for c in feat_cols]).reshape(1, -1)

# -------------------------
# PREDICT PD PARAMETERS
# -------------------------
pred_emax = float(emax_model.predict(X)[0])
pred_ec50 = float(ec50_model.predict(X)[0])

print(f"\nPredicted parameters:")
print(f"  Emax = {pred_emax:.3f}")
print(f"  EC50 = {pred_ec50:.3f}\n")

# -------------------------
# SIMULATE PK/PD
# -------------------------
t = generate_time_grid(hours=SIM_HOURS, dt_min=DT_MIN)
ke = ke_from_half_life(T_HALF)

C = concentration_one_compartment(
    t, D_mg=DOSE, Vd_L=Vd, ke=ke, use_first_order_absorption=False
)

pop_hr = emax_pd(C, mean_hr, POP_Emax, POP_EC50)
personal_hr = emax_pd(C, mean_hr, pred_emax, pred_ec50)

# -------------------------
# SAVE RESULTS
# -------------------------
pd.DataFrame({
    "time_h": t,
    "concentration": C,
    "pop_hr": pop_hr,
    "personal_hr": personal_hr
}).to_csv(OUT_CSV, index=False)

print(f"Saved results → {OUT_CSV}")

# -------------------------
# PLOT RESULTS
# -------------------------
plt.figure(figsize=(10, 6))
plt.plot(t, pop_hr, '--', label="Population PD")
plt.plot(t, personal_hr, label="Personalized PD", linewidth=2)
plt.hlines(mean_hr, 0, t[-1], colors='gray', linestyles=':',
           label=f"Baseline HR ({mean_hr:.1f} bpm)")
plt.xlabel("Time (hours)")
plt.ylabel("Heart Rate (bpm)")
plt.title("Population vs Personalized HR Response")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(OUT_PLOT, dpi=200)
plt.show()

print(f"Saved plot → {OUT_PLOT}")
