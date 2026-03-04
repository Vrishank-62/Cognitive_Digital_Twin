"""
realtime_twin.py
Real-time ECG → HR features → ML PD prediction → live PD curve update.
Fully fixed version with safe model loader.
"""

import serial
import time
import os
import numpy as np
import joblib
from collections import deque
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib.pyplot as plt

from pkpd import (
    concentration_one_compartment,
    emax_pd,
    ke_from_half_life,
    generate_time_grid
)

# --------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------
PORT = "COM5"
BAUD = 115200
FS = 200.0
BUFFER_SEC = 30.0
predict_interval_s = 5.0

MODEL_DIR = "models"

DOSE = 50.0
Vd = 40.0
T_HALF = 4.0
SIM_HOURS = 8.0

# --------------------------------------------------------------
# SAFE MODEL LOADER (solves “dict has no attribute predict”)
# --------------------------------------------------------------
def load_model(path):
    """Load a joblib file that may contain:
    - a model directly
    - a dict with {"model": model, ...}
    - a dict with nested items
    """
    obj = joblib.load(path)

    # Model directly
    if hasattr(obj, "predict"):
        return obj

    # Model inside dict
    if isinstance(obj, dict):
        for k, v in obj.items():
            if hasattr(v, "predict"):
                return v

    raise ValueError(f"❌ No model found inside {path}")


# --------------------------------------------------------------
# Load models + scaler + feature order
# --------------------------------------------------------------
emax_model = load_model(f"{MODEL_DIR}/rf_emax.joblib")
ec50_model = load_model(f"{MODEL_DIR}/rf_ec50.joblib")

scaler_path = f"{MODEL_DIR}/scaler.joblib"
scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None

feature_cols_path = f"{MODEL_DIR}/feature_cols.joblib"
feature_cols = joblib.load(feature_cols_path) if os.path.exists(feature_cols_path) else \
    ["mean_hr", "rmssd_ms", "sdnn_ms", "weight", "age"]

# --------------------------------------------------------------
# ECG BUFFER
# --------------------------------------------------------------
buffer_len = int(BUFFER_SEC * FS)
buf = deque(maxlen=buffer_len)

# --------------------------------------------------------------
# SERIAL
# --------------------------------------------------------------
ser = serial.Serial(PORT, BAUD, timeout=1)

# --------------------------------------------------------------
# INITIAL PD SIMULATION GRID
# --------------------------------------------------------------
t_sim = generate_time_grid(hours=SIM_HOURS, dt_min=1.0)
ke = ke_from_half_life(T_HALF)
C_t = concentration_one_compartment(
    t_sim, D_mg=DOSE, Vd_L=Vd, ke=ke,
    use_first_order_absorption=False
)

# --------------------------------------------------------------
# PLOT SETUP
# --------------------------------------------------------------
plt.ion()
fig, ax = plt.subplots(figsize=(10, 6))

pop_line, = ax.plot(
    t_sim,
    emax_pd(C_t, 70, 12, 1.0),
    linestyle="--",
    label="Population PD"
)

personal_line, = ax.plot(
    t_sim,
    emax_pd(C_t, 70, 8, 0.8),
    linewidth=2,
    label="Personalized PD"
)

baseline_line, = ax.plot(
    t_sim,
    np.full_like(t_sim, 70),
    color='gray',
    linestyle=':',
    label='Baseline HR'
)

ax.set_xlabel("Time (hours)")
ax.set_ylabel("Heart Rate (bpm)")
ax.set_ylim(40, 160)
ax.legend()
plt.tight_layout()
plt.show()

# --------------------------------------------------------------
# FILTERS + FEATURE EXTRACTION
# --------------------------------------------------------------
def bandpass_filter(sig, low=0.5, high=40, fs=FS):
    b, a = butter(3, [low/(0.5*fs), high/(0.5*fs)], btype='band')
    return filtfilt(b, a, sig)

def compute_features(buffer, fs=FS):
    arr = np.array(buffer)
    if len(arr) < fs * 5:
        return None

    arr = arr - np.mean(arr)

    try:
        filt = bandpass_filter(arr, fs=fs)
    except:
        return None

    # Peak detection
    peaks, _ = find_peaks(
        filt, distance=int(fs*0.4),
        prominence=np.std(filt)*0.3
    )

    if len(peaks) < 2:
        return None

    # RR intervals
    times = np.arange(len(arr)) / fs
    peak_times = times[peaks]
    rr = np.diff(peak_times)

    mean_hr = 60.0 / np.mean(rr)
    sdnn = np.std(rr * 1000.0)
    rmssd = np.sqrt(np.mean(np.diff(rr * 1000.0)**2))

    return {
        "mean_hr": mean_hr,
        "sdnn_ms": sdnn,
        "rmssd_ms": rmssd
    }

print("Real-time Digital Twin Running... Press CTRL+C to stop.")

# --------------------------------------------------------------
# MAIN LOOP
# --------------------------------------------------------------
last_predict = time.time()

try:
    while True:

        # 1. Read one line from ESP32
        raw = ser.readline().decode(errors='ignore').strip()
        if raw == "":
            continue

        try:
            v = float(raw)
        except:
            continue

        buf.append(v)

        # 2. Predict every N seconds
        if time.time() - last_predict < predict_interval_s:
            continue

        feats = compute_features(buf)
        if feats is None:
            last_predict = time.time()
            continue

        # 3. Build feature vector in correct order
        feat_values = []
        for col in feature_cols:
            if col == "mean_hr":
                feat_values.append(feats["mean_hr"])
            elif col in ["rmssd_ms", "rmssd"]:
                feat_values.append(feats["rmssd_ms"])
            elif col in ["sdnn_ms", "sdnn"]:
                feat_values.append(feats["sdnn_ms"])
            elif col == "weight":
                feat_values.append(70)  # default
            elif col == "age":
                feat_values.append(25)  # default
            else:
                feat_values.append(0)

        X = np.array(feat_values).reshape(1, -1)

        if scaler is not None:
            Xs = scaler.transform(X)
        else:
            Xs = X

        # 4. Predict PD parameters
        pred_emax = float(emax_model.predict(Xs)[0])
        pred_ec50 = float(ec50_model.predict(Xs)[0])

        print(
            f"[{time.strftime('%H:%M:%S')}] "
            f"HR={feats['mean_hr']:.1f} bpm  "
            f"RMSSD={feats['rmssd_ms']:.1f} ms → "
            f"Emax={pred_emax:.2f}, EC50={pred_ec50:.2f}"
        )

        # 5. update personalized PD curve
        personal_pd = emax_pd(C_t, feats["mean_hr"], pred_emax, pred_ec50)

        personal_line.set_ydata(personal_pd)
        baseline_line.set_ydata([feats["mean_hr"]] * len(t_sim))

        ax.relim()
        ax.autoscale_view()
        fig.canvas.draw()
        fig.canvas.flush_events()

        last_predict = time.time()

except KeyboardInterrupt:
    print("Stopped.")
    ser.close()
    plt.ioff()
    plt.show()
