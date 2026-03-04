import serial
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, butter, filtfilt

# ---------------------------
# Configuration
# ---------------------------
PORT = 'COM5'           # Change to your ESP32 port
BAUD_RATE = 115200
DURATION = 10            # seconds to record
FS = 250              # sampling frequency (Hz)

# ---------------------------
# Initialize serial
# ---------------------------
print(f"Collecting {DURATION} seconds of ECG data...")

ser = serial.Serial(PORT, BAUD_RATE, timeout=1)
time.sleep(2)  # allow serial to stabilize

data = []
expected_samples = int(DURATION * FS)
start_time = time.time()

while len(data) < expected_samples:
    if ser.in_waiting > 0:
        try:
            val = float(ser.readline().decode('utf-8').strip())
            data.append(val)
        except:
            continue

ser.close()

actual_duration = len(data) / FS
print(f"Collected {len(data)} samples (~{actual_duration:.2f} seconds)")

# ---------------------------
# Convert to numpy array
# ---------------------------
ecg = np.array(data)
t = np.linspace(0, actual_duration, len(ecg))

# ---------------------------
# Bandpass filter (remove noise)
# ---------------------------
def bandpass_filter(signal, lowcut=0.5, highcut=40.0, fs=250, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, signal)

ecg_filt = bandpass_filter(ecg)

# ---------------------------
# Detect R-peaks
# ---------------------------
peaks, _ = find_peaks(
    ecg_filt, 
    distance=FS * 0.5, 
    height=np.mean(ecg_filt) + 0.3 * np.std(ecg_filt)
)
rr_intervals = np.diff(peaks) / FS * 1000  # convert to ms

if len(rr_intervals) > 1:
    hr = 60000 / np.mean(rr_intervals)
    sdnn = np.std(rr_intervals)
    rmssd = np.sqrt(np.mean(np.square(np.diff(rr_intervals))))
else:
    hr, sdnn, rmssd = np.nan, np.nan, np.nan

# ---------------------------
# Display results
# ---------------------------
print(f"Overall mean HR (bpm): {hr:.2f}")
print(f"Overall SDNN (ms): {sdnn:.2f}")
print(f"Overall RMSSD (ms): {rmssd:.2f}")

# ---------------------------
# Save features
# ---------------------------
features = pd.DataFrame({
    "Mean_HR_bpm": [hr],
    "SDNN_ms": [sdnn],
    "RMSSD_ms": [rmssd],
    "Samples_Collected": [len(ecg)],
    "Actual_Duration_s": [actual_duration]
})
features.to_csv("ecg_features.csv", index=False)
print("✅ Saved ECG features to ecg_features.csv")

# ---------------------------
# Plot ECG signal
# ---------------------------
plt.figure(figsize=(12, 5))
plt.plot(t, ecg_filt, label="Filtered ECG", color='navy')
plt.scatter(t[peaks], ecg_filt[peaks], color='red', label='R-peaks', s=25)
plt.title(f"Cleaned ECG Signal ({actual_duration:.1f} seconds)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude (mV)")
plt.legend()
plt.tight_layout()
plt.savefig("ecg_clean.png", dpi=150)
plt.show()
print("✅ Saved ECG plot to ecg_clean.png")