import numpy as np
import struct
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, butter, filtfilt

def classify_rr(rr):
    if len(rr) < 2:
        return "No Data"
    
    std_rr = np.std(rr)
    rmssd = np.sqrt(np.mean(np.diff(rr)**2))

    if std_rr < 0.05 and rmssd < 0.05:
        return "Normal"
    elif std_rr < 0.15:
        return "Irregular"
    else:
        return "AFib"

# =========================
# STEP 1: GENERATE ECG DATA (Improved)
# =========================

sampling_rate = 250
duration = 20
total_samples = sampling_rate * duration

time = np.arange(total_samples) / sampling_rate
ecg = np.zeros_like(time)

mode = "normal"   # normal / irregular / afib

peak_times = []
t = 0

while t < duration:
    if mode == "normal":
        rr = np.random.normal(0.8, 0.02)
    elif mode == "irregular":
        rr = np.random.normal(0.8, 0.1)
    else:
        rr = np.random.uniform(0.4, 1.2)

    t += rr
    peak_times.append(t)

# Create realistic QRS spikes
for pt in peak_times:
    idx = int(pt * sampling_rate)
    if idx < total_samples:
        ecg[idx:idx+2] += 2.5
        ecg[idx+2:idx+5] -= 1.0

# Add baseline + noise
ecg += 0.1 * np.sin(2 * np.pi * 0.5 * time)
ecg += 0.05 * np.random.randn(total_samples)

# Convert to int
ecg_int = (ecg * 1000).astype(np.int16)
timestamps = (time * 1e6).astype(np.int64)

# Write binary
with open("ecg_data.bin", "wb") as f:
    for val, ts in zip(ecg_int, timestamps):
        f.write(struct.pack("<hq", val, ts))

print("✅ ECG file generated")

# =========================
# STEP 2: READ DATA
# =========================

ecg_values = []
timestamps = []

with open("ecg_data.bin", "rb") as f:
    while True:
        chunk = f.read(10)
        if len(chunk) < 10:
            break
        val, ts = struct.unpack("<hq", chunk)
        ecg_values.append(val)
        timestamps.append(ts / 1e6)

ecg_array = np.array(ecg_values)
timestamps = np.array(timestamps)

# =========================
# STEP 3: FILTER + PEAK DETECTION (Improved)
# =========================

# Bandpass filter
def bandpass(signal, fs):
    low, high = 0.5, 40
    nyq = 0.5 * fs
    b, a = butter(2, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, signal)

filtered_ecg = bandpass(ecg_array, sampling_rate)

# Normalize
ecg_norm = (filtered_ecg - np.mean(filtered_ecg)) / np.std(filtered_ecg)

# Adaptive peak detection
peaks, properties = find_peaks(
    ecg_norm,
    height=np.percentile(ecg_norm, 95),  # adaptive threshold
    distance=int(0.5 * sampling_rate)
)

# =========================
# STEP 4: RR + HEART RATE
# =========================

peak_times = timestamps[peaks]
rr_intervals = np.diff(peak_times)

# Keep valid RR only
valid_mask = (rr_intervals > 0.4) & (rr_intervals < 1.5)
rr_intervals = rr_intervals[valid_mask]

heart_rates = 60 / rr_intervals if len(rr_intervals) > 0 else []

avg_hr = np.mean(heart_rates) if len(heart_rates) > 0 else 0

print("❤️ Heart Rates:", heart_rates)
print("📊 Avg HR:", avg_hr)

# =========================
# STEP 5: AFIB DETECTION
# =========================

if len(rr_intervals) > 1:
    std_rr = np.std(rr_intervals)
    rmssd = np.sqrt(np.mean(np.diff(rr_intervals)**2))
else:
    std_rr, rmssd = 0, 0

print("STD RR:", std_rr)
print("RMSSD:", rmssd)

# classification
if std_rr < 0.05 and rmssd < 0.05:
    result = "Normal"
elif std_rr < 0.15:
    result = "Irregular"
else:
    result = "AFib"

# =========================
# FINAL REPORT
# =========================

print("\n====== FINAL REPORT ======")
print("Total Beats Detected:", len(peaks))
print("Average Heart Rate:", round(avg_hr, 2), "BPM")
print("Rhythm:", result)
print("==========================")

# =========================
# STEP 5.5: SEGMENT ANALYSIS
# =========================

segment_size = 10  # seconds
segments = []

for start in np.arange(0, timestamps[-1], segment_size):
    end = start + segment_size

    mask = (peak_times >= start) & (peak_times < end)
    segment_peaks = peak_times[mask]

    rr = np.diff(segment_peaks)

    label = classify_rr(rr)

    segments.append((start, end, label))

# =========================
# STEP 6: PLOT (SEGMENTED)
# =========================

plt.figure(figsize=(12,5))

for start, end, label in segments:
    mask = (timestamps >= start) & (timestamps < end)

    if label == "Normal":
        color = "green"
    elif label == "Irregular":
        color = "orange"
    else:
        color = "red"

    plt.plot(timestamps[mask], filtered_ecg[mask], color=color)

# Plot peaks
plt.scatter(peak_times, filtered_ecg[peaks], color="black", s=10)

plt.title("ECG Segmentation (Green=Normal, Orange=Irregular, Red=AFib)")
plt.xlabel("Time (s)")
plt.ylabel("ECG")
plt.grid()

plt.show()