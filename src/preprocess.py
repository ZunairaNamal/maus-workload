"""Signal filtering and beat detection.

All filters are zero-phase (filtfilt), so they do not shift peaks in time.
"""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

# Pass bands chosen from standard practice:
#   ECG: 0.5-40 Hz removes baseline wander (breathing, movement) and high-frequency noise
#   PPG: 0.5-8 Hz keeps the pulse wave and its first harmonics
#   GSR: low-pass 1 Hz, skin conductance changes slowly
BANDS = {"ecg": (0.5, 40.0), "ppg_finger": (0.5, 8.0), "ppg_wrist": (0.5, 8.0)}
GSR_LOWPASS = 1.0


def bandpass(x, fs, low, high, order=4):
    b, a = butter(order, [low, high], btype="bandpass", fs=fs)
    return filtfilt(b, a, x)


def lowpass(x, fs, cutoff, order=4):
    b, a = butter(order, cutoff, btype="lowpass", fs=fs)
    return filtfilt(b, a, x)


def clean(modality, x, fs):
    if modality == "gsr":
        return lowpass(x, fs, GSR_LOWPASS)
    low, high = BANDS[modality]
    return bandpass(x, fs, low, high)


def _r_peaks(x, fs):
    """R peaks via QRS energy (a simplified Pan-Tompkins approach).

    The 5-15 Hz band keeps the steep QRS slopes and suppresses the slower P and T waves.
    Squaring and a 100 ms moving average give one smooth bump per QRS complex, so a deep
    T wave or S wave can no longer be mistaken for a second beat. Each bump is then refined
    to the sample with the largest absolute amplitude within +/-80 ms.
    """
    q = bandpass(x, fs, 5.0, 15.0) ** 2
    w = int(0.1 * fs)
    env = np.convolve(q, np.ones(w) / w, mode="same")
    bumps, _ = find_peaks(env, distance=int(0.33 * fs), height=0.3 * np.percentile(env, 99))
    h = int(0.08 * fs)
    xa = np.abs(x - np.median(x))
    return np.array([max(0, b - h) + np.argmax(xa[max(0, b - h):b + h]) for b in bumps], dtype=int)


def detect_beats(modality, x_clean, fs):
    """Return beat locations (sample indices).

    ECG: R peaks from QRS energy (see _r_peaks).
    PPG: systolic peaks with a refractory distance of 0.33 s (max 180 bpm) and an
    adaptive height threshold.
    """
    if modality == "ecg":
        return _r_peaks(x_clean, fs)
    x = x_clean
    distance = int(0.33 * fs)
    height = np.percentile(x, 60)
    prominence = 0.3 * (np.percentile(x, 99) - np.percentile(x, 1))
    peaks, _ = find_peaks(x, distance=distance, height=height, prominence=prominence)
    return peaks


def beat_intervals(peaks, fs):
    """Inter-beat intervals in ms, with physiologically implausible intervals removed
    (outside 300-2000 ms, or more than 20 % away from the local median)."""
    ibi = np.diff(peaks) / fs * 1000.0
    times = peaks[1:] / fs
    ok = (ibi > 300) & (ibi < 2000)
    ibi, times = ibi[ok], times[ok]
    if len(ibi) >= 5:
        med = np.array([np.median(ibi[max(0, i - 5):i + 6]) for i in range(len(ibi))])
        ok = np.abs(ibi - med) < 0.2 * med
        ibi, times = ibi[ok], times[ok]
    return ibi, times
