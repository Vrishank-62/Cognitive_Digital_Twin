"""
train_model.py
Train ML models to predict PD parameters (Emax, EC50) from baseline + PK features.
Includes:
- correlation reporting
- feature scaling
- predicted vs actual plotting
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# -------------------------------------------------------
# 1. LOAD DATA
# -------------------------------------------------------
def load_subjects(csv_path=os.path.join(DATA_DIR, "virtual_cohort_subjects.csv")):
    df = pd.read_csv(csv_path)
    return df


# -------------------------------------------------------
# 2. BUILD FEATURES
# -------------------------------------------------------
def build_features(df):
    """
    Construct feature matrix X and targets y (Emax, EC50).
    Uses both physiology and PK parameters.
    """

    # NEW: include PK features to improve EC50 prediction
    feature_cols = [
        "age",
        "weight",
        "baseline_hr",
        "rmssd",
        "spo2",
        "Vd",
        "t_half",
    ]

    X = df[feature_cols].values
    y_emax = df["Emax"].values
    y_ec50 = df["EC50"].values

    return X, y_emax, y_ec50, feature_cols


# -------------------------------------------------------
# 3. TRAIN + SAVE MODEL
# -------------------------------------------------------
def train_and_save(X, y, model_path, random_state=42):

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    # scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # RF model
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=random_state,
        n_jobs=-1,
        min_samples_leaf=2,
    )

    print("\nTraining model:", model_path)
    model.fit(X_train_s, y_train)

    # evaluate
    y_pred = model.predict(X_test_s)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"  Test MSE: {mse:.4f}")
    print(f"  Test R²:  {r2:.4f}")

    # save model + scaler together
    joblib.dump({"model": model, "scaler": scaler}, model_path)
    print(f"  Saved model → {model_path}")

    # save test predictions for plotting later
    return model, scaler, (X_test, y_test, y_pred)


# -------------------------------------------------------
# 4. VISUALIZATION
# -------------------------------------------------------
def plot_predictions(y_test, y_pred, title, fname):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(title)
    plt.grid(True)
    plt.savefig(fname, dpi=160)
    plt.close()
    print(f"  Saved plot → {fname}")


# -------------------------------------------------------
# MAIN EXECUTION
# -------------------------------------------------------
if __name__ == "__main__":

    print("\nLoading dataset…")
    df = load_subjects()
    print(f"Loaded {len(df)} subjects\n")

    # Show correlations
    print("Correlation with Emax:")
    print(df.corr(numeric_only=True)["Emax"].sort_values(ascending=False), "\n")

    print("Correlation with EC50:")
    print(df.corr(numeric_only=True)["EC50"].sort_values(ascending=False), "\n")

    # Extract features
    X, y_emax, y_ec50, feature_cols = build_features(df)

    # save used features
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_cols.joblib"))

    # Train Emax model
    model_e, scaler_e, stats_e = train_and_save(
        X, y_emax, os.path.join(MODEL_DIR, "rf_emax.joblib")
    )

    # Train EC50 model
    model_ec50, scaler_ec50, stats_ec50 = train_and_save(
        X, y_ec50, os.path.join(MODEL_DIR, "rf_ec50.joblib")
    )

    # plotting
    _, y_emax_test, y_emax_pred = stats_e[0], stats_e[1], stats_e[2]
    plot_predictions(
        stats_e[1], stats_e[2],
        "Emax: Predicted vs Actual",
        os.path.join(MODEL_DIR, "emax_pred_vs_actual.png")
    )

    plot_predictions(
        stats_ec50[1], stats_ec50[2],
        "EC50: Predicted vs Actual",
        os.path.join(MODEL_DIR, "ec50_pred_vs_actual.png")
    )

    print("\n✔ Training complete.")
    print(f"Models & plots saved in → {MODEL_DIR}/")
