import serial
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

"""# ---- User Config ----
PORT = "COM5"
BAUD = 115200
DURATION_SEC = 30
OUTPUT_CSV = "ecg_data.csv"""

# ---- Setup Serial ----
ser = serial.Serial(PORT, BAUD, timeout=1)
print(f"Connected to {PORT} at {BAUD} baud")
data = []

# ---- Real-time Plot Setup ----
plt.ion()
fig, ax = plt.subplots()
line, = ax.plot([], [])
ax.set_xlabel("Samples")
ax.set_ylabel("ECG Value")
ax.set_title("Live ECG from ESP32")

start_time = datetime.now()
print("Recording...")

while (datetime.now() - start_time).seconds < DURATION_SEC:
    try:
        raw = ser.readline().decode().strip()
        if raw.isdigit():
            val = int(raw)
            data.append(val)

            # Live plot update
            line.set_xdata(range(len(data)))
            line.set_ydata(data)
            ax.relim()
            ax.autoscale_view()
            plt.pause(0.001)
    except Exception as e:
        print("Error:", e)
        break

# ---- Save to CSV ----
ser.close()
plt.ioff()
plt.show()

df = pd.DataFrame({"ecg_value": data})
df.to_csv(OUTPUT_CSV, index=False)
print(f"ECG data saved to {OUTPUT_CSV}")
