import streamlit as st
import numpy as np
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

import struct

def read_ecg_file(file):
    ecg_values = []
    timestamps = []

    data = file.read()

    for i in range(0, len(data), 10):
        chunk = data[i:i+10]
        if len(chunk) < 10:
            break
        
        val, ts = struct.unpack("<hq", chunk)
        ecg_values.append(val)
        timestamps.append(ts / 1e6)  # convert to seconds

    return np.array(timestamps), np.array(ecg_values)

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="ECG Monitor", layout="wide")

st.title("🫀 AI ECG Monitoring Dashboard")

# -----------------------------
# SIDEBAR
# -----------------------------
mode = st.sidebar.selectbox("Select Signal Type", ["normal", "irregular", "afib"])
duration = st.sidebar.slider("Duration (seconds)", 10, 60, 20)

uploaded_file = st.sidebar.file_uploader("Upload ECG .bin file", type=["bin"])

# -----------------------------
# INPUT SOURCE (FILE OR SIMULATION)
# -----------------------------

if uploaded_file is not None:
    st.success("Using uploaded ECG file")

    time, ecg = read_ecg_file(uploaded_file)

    fs = int(1 / np.mean(np.diff(time)))  # estimate sampling rate
    duration = time[-1]

else:
    fs = 250
    total_samples = fs * duration
    time = np.arange(total_samples) / fs
    ecg = np.zeros_like(time)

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

    for pt in peak_times:
        idx = int(pt * fs)
        if idx < total_samples:
            ecg[idx:idx+2] += 2.5
            ecg[idx+2:idx+5] -= 1.0

    ecg += 0.1 * np.sin(2 * np.pi * 0.5 * time)
    ecg += 0.05 * np.random.randn(total_samples)

# -----------------------------
# FILTER
# -----------------------------
def bandpass(signal, fs):
    low, high = 0.5, 40
    nyq = 0.5 * fs
    b, a = butter(2, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, signal)

filtered = bandpass(ecg, fs)
norm = (filtered - np.mean(filtered)) / np.std(filtered)

# -----------------------------
# PEAK DETECTION
# -----------------------------
peaks, _ = find_peaks(
    norm,
    height=np.percentile(norm, 95),
    distance=int(0.5 * fs)
)

peak_times = time[peaks]
rr = np.diff(peak_times)

rr = rr[(rr > 0.4) & (rr < 1.5)]

# -----------------------------
# SEGMENT ANALYSIS
# -----------------------------
segment_size = 10  # seconds
segments = []

for start in np.arange(0, duration, segment_size):
    end = start + segment_size

    mask = (peak_times >= start) & (peak_times < end)
    segment_peaks = peak_times[mask]

    seg_rr = np.diff(segment_peaks)

    label = classify_rr(seg_rr)
    segments.append((start, end, label))

# -----------------------------
# METRICS
# -----------------------------
if len(rr) > 0:
    hr = 60 / rr
    avg_hr = np.mean(hr)
else:
    avg_hr = 0

if len(rr) > 1:
    std_rr = np.std(rr)
    rmssd = np.sqrt(np.mean(np.diff(rr)**2))
else:
    std_rr, rmssd = 0, 0

st.subheader("⚠️ Detected Events")

for start, end, label in segments:
    if label == "AFib":
        st.error(f"AF detected from {start:.1f}s to {end:.1f}s")
    elif label == "Irregular":
        st.warning(f"Irregular rhythm from {start:.1f}s to {end:.1f}s")

# -----------------------------
# CLASSIFICATION
# -----------------------------
if std_rr < 0.05 and rmssd < 0.05:
    result = "Normal"
    color = "green"
elif std_rr < 0.15:
    result = "Irregular"
    color = "orange"
else:
    result = "AFib"
    color = "red"

# -----------------------------
# UI METRICS
# -----------------------------
col1, col2, col3 = st.columns(3)

col1.metric("❤️ Heart Rate", f"{avg_hr:.1f} BPM")
col2.metric("📊 STD RR", f"{std_rr:.3f}")
col3.metric("🧠 Rhythm", result)

if result == "AFib":
    st.error("⚠️ Possible Atrial Fibrillation Detected")
elif result == "Irregular":
    st.warning("⚠️ Irregular Rhythm Detected")
else:
    st.success("✅ Normal Rhythm")

# -----------------------------
# PLOT
# -----------------------------
fig, ax = plt.subplots(figsize=(12, 4))

for start, end, label in segments:
    mask = (time >= start) & (time < end)

    if label == "Normal":
        color = "green"
    elif label == "Irregular":
        color = "orange"
    else:
        color = "red"

    ax.plot(time[mask], filtered[mask], color=color)

# Peaks
ax.scatter(peak_times, filtered[peaks], color="black", s=15)

ax.set_title("Segmented ECG Analysis")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Amplitude")
ax.grid()

st.pyplot(fig)