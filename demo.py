"""
demo.py
Load trained models and run a demo personalized PD prediction for a sample baseline.
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pkpd import generate_time_grid, concentration_one_compartment, emax_pd, ke_from_half_life

MODEL_DIR = "models"

def load_models():
    model_e = joblib.load(f"{MODEL_DIR}/rf_emax.joblib")
    model_ec50 = joblib.load(f"{MODEL_DIR}/rf_ec50.joblib")
    feature_cols = joblib.load(f"{MODEL_DIR}/feature_cols.joblib")
    return model_e, model_ec50, feature_cols

def demo_prediction(baseline_features, D=50.0, Vd=40.0, t_half=4.0, hours=8):
    """
    baseline_features: dict with same order as feature_cols
    returns time grid + population PD + personalized PD
    """
    model_e, model_ec50, feature_cols = load_models()
    X = np.array([baseline_features[c] for c in feature_cols]).reshape(1, -1)
    # predict PD params for this person
    pred_emax = float(model_e.predict(X)[0])
    pred_ec50 = float(model_ec50.predict(X)[0])
    print("Predicted Emax:", pred_emax, "Predicted EC50:", pred_ec50)
    # population (nominal) PD params — choose same as used in virtual cohort generation
    pop_emax = 12.0
    pop_ec50 = 1.0
    # time grid
    t = generate_time_grid(hours=hours, dt_min=1.0)
    ke = ke_from_half_life(t_half)
    # concentration (population Vd assumed; you can also predict Vd but we'll use given)
    C_t = concentration_one_compartment(t, D_mg=D, Vd_L=Vd, ke=ke, use_first_order_absorption=False)
    # population PD curve (use population Emax/EC50)
    pop_pd = emax_pd(C_t, baseline_features["baseline_hr"], pop_emax, pop_ec50)
    # personalized PD curve using predicted params
    personal_pd = emax_pd(C_t, baseline_features["baseline_hr"], pred_emax, pred_ec50)
    # build DataFrame for plotting
    df = pd.DataFrame({"time_h": t, "C": C_t, "pop_hr": pop_pd, "personal_hr": personal_pd})
    return df

def plot_demo(df, baseline_hr):
    plt.figure(figsize=(10,6))
    plt.plot(df["time_h"], df["pop_hr"], label="Population PD prediction", linestyle="--")
    plt.plot(df["time_h"], df["personal_hr"], label="Personalized PD prediction", linewidth=2)
    plt.hlines(baseline_hr, xmin=df["time_h"].min(), xmax=df["time_h"].max(), color='gray', alpha=0.6, label="Baseline HR")
    plt.xlabel("Time (hours)")
    plt.ylabel("Heart Rate (bpm)")
    plt.title("Population vs Personalized PD Predictions")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    # sample baseline (this simulates the real user's baseline features you would later read from AD8232)
    baseline = {
        "age": 28.0,
        "weight": 72.0,
        "baseline_hr": 68.0,
        "rmssd": 28.0,
        "spo2": 98.0
    }
    df = demo_prediction(baseline, D=50.0, Vd=40.0, t_half=4.0, hours=8)
    plot_demo(df, baseline_hr=baseline["baseline_hr"])
