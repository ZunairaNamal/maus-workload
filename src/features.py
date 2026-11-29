"""Window-level feature extraction.

Each 5-minute trial is cut into overlapping windows (default 60 s long, 30 s step).
For every window we compute:
  - heart rate variability (HRV) features from ECG or PPG beat intervals
  - skin conductance (GSR) features
"""
import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d
from scipy.signal import welch, find_peaks

from .preprocess import clean, detect_beats, beat_intervals


def hrv_features(ibi):
    """Time- and frequency-domain HRV features from inter-beat intervals (ms)."""
    f = {}
    if len(ibi) < 10:
        return None
    d = np.diff(ibi)
    f["mean_ibi"] = np.mean(ibi)
    f["mean_hr"] = 60000.0 / np.mean(ibi)
    f["sdnn"] = np.std(ibi, ddof=1)
    f["rmssd"] = np.sqrt(np.mean(d ** 2))
    f["pnn50"] = 100.0 * np.mean(np.abs(d) > 50)

    # Frequency domain: resample the irregular interval series at 4 Hz, then Welch PSD.
    t = np.cumsum(ibi) / 1000.0
    if t[-1] - t[0] >= 30:
        grid = np.arange(t[0], t[-1], 0.25)
        series = interp1d(t, ibi, kind="cubic")(grid)
        series = series - series.mean()
        fr, p = welch(series, fs=4.0, nperseg=min(len(series), 128))
        lf = trapezoid(p[(fr >= 0.04) & (fr < 0.15)], fr[(fr >= 0.04) & (fr < 0.15)])
        hf = trapezoid(p[(fr >= 0.15) & (fr < 0.40)], fr[(fr >= 0.15) & (fr < 0.40)])
        f["lf"], f["hf"] = lf, hf
        f["lf_hf"] = lf / hf if hf > 0 else np.nan
    else:
        f["lf"] = f["hf"] = f["lf_hf"] = np.nan
    return f


def gsr_features(x, fs):
    """Skin conductance level (tonic) and response (phasic) features."""
    tonic_win = int(4 * fs)                                  # 4 s moving average ~ tonic level
    kernel = np.ones(tonic_win) / tonic_win
    tonic = np.convolve(x, kernel, mode="same")
    phasic = x - tonic
    peaks, props = find_peaks(phasic, prominence=0.01 * (np.ptp(x) + 1e-9), distance=int(1 * fs))
    dur_min = len(x) / fs / 60.0
    return {
        "scl_mean": np.mean(x),
        "scl_slope": np.polyfit(np.arange(len(x)) / fs, x, 1)[0],
        "scl_std": np.std(x),
        "scr_rate": len(peaks) / dur_min,
        "scr_amp_mean": np.mean(props["prominences"]) if len(peaks) else 0.0,
    }


def window_bounds(n_samples, fs, win_s, step_s, skip_s=5):
    """Start/end indices of windows; the first few seconds of a trial are skipped."""
    start, win, step = int(skip_s * fs), int(win_s * fs), int(step_s * fs)
    return [(s, s + win) for s in range(start, n_samples - win + 1, step)]


def extract_trial(modality, x, fs, win_s=60, step_s=30):
    """List of feature dicts, one per window, for one trial of one modality."""
    xc = clean(modality, x, fs)
    rows = []
    if modality == "gsr":
        for s, e in window_bounds(len(xc), fs, win_s, step_s):
            rows.append(gsr_features(xc[s:e], fs))
        return rows

    peaks = detect_beats(modality, xc, fs)
    ibi, times = beat_intervals(peaks, fs)
    for s, e in window_bounds(len(xc), fs, win_s, step_s):
        sel = (times >= s / fs) & (times < e / fs)
        rows.append(hrv_features(ibi[sel]))
    return rows
