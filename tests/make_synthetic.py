"""Create a small fake dataset in the MAUS folder layout, to test the pipeline end to end.

The signals are crude simulations (higher workload -> faster, less variable heart rate and
higher skin conductance). They only check that the code runs; they say nothing about
real physiology.

    python tests/make_synthetic.py --out synthetic_data --subjects 4
    python run.py --data synthetic_data --out results_synthetic
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import SUBJECTS, TRIALS, TRIAL_LEVEL, pixart_fs

FS = 256.0
DUR = 300  # seconds per trial


def beat_times(rng, hr, hrv_ms, dur):
    t, out = 0.0, []
    while t < dur:
        ibi = 60.0 / hr + rng.normal(0, hrv_ms / 1000.0) + 0.02 * np.sin(2 * np.pi * 0.25 * t)
        t += max(ibi, 0.35)
        out.append(t)
    return np.array(out)


def pulse_train(times, fs, dur, width, shape="ecg"):
    t = np.arange(int(dur * fs)) / fs
    x = np.zeros_like(t)
    for bt in times:
        i0, i1 = int((bt - 0.5) * fs), int((bt + 0.8) * fs)
        i0, i1 = max(i0, 0), min(i1, len(t))
        tt = t[i0:i1] - bt
        if shape == "ecg":
            x[i0:i1] += np.exp(-(tt / width) ** 2) - 0.15 * np.exp(-((tt - 0.25) / 0.06) ** 2)
        else:
            x[i0:i1] += np.exp(-((tt - 0.15) / 0.12) ** 2)
    return t, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_data")
    ap.add_argument("--subjects", type=int, default=4)
    args = ap.parse_args()
    rng = np.random.default_rng(1)

    for subj in SUBJECTS[:args.subjects]:
        d = Path(args.out) / subj
        d.mkdir(parents=True, exist_ok=True)
        base_hr, base_scl = rng.uniform(62, 80), rng.uniform(2, 8)
        ecg, ppg, gsr, pix = {}, {}, {}, {}
        for trial in TRIALS:
            lvl = TRIAL_LEVEL[trial]
            hr = base_hr + 2.5 * lvl + rng.normal(0, 1)
            beats = beat_times(rng, hr, hrv_ms=45 - 8 * lvl, dur=DUR)
            t, e = pulse_train(beats, FS, DUR, 0.012, "ecg")
            ecg[trial] = e + 0.3 * np.sin(2 * np.pi * 0.2 * t) + 0.05 * rng.normal(size=len(t))
            _, p = pulse_train(beats + 0.2, FS, DUR, 0, "ppg")
            ppg[trial] = p + 0.2 * np.sin(2 * np.pi * 0.1 * t) + 0.03 * rng.normal(size=len(t))
            scl = base_scl + 0.6 * lvl + 0.002 * t
            scr = np.zeros_like(t)
            for st in rng.uniform(0, DUR, size=int((4 + 3 * lvl) * DUR / 60)):
                m = t > st
                scr[m] += 0.15 * np.exp(-(t[m] - st) / 3) * (1 - np.exp(-(t[m] - st) / 0.7))
            gsr[trial] = scl + scr + 0.01 * rng.normal(size=len(t))
            fs_p = pixart_fs(subj)
            _, pw = pulse_train(beats + 0.25, fs_p, DUR, 0, "ppg")
            pix[trial] = pw + 0.08 * rng.normal(size=len(pw))

        for name, sig in [("inf_ecg.csv", ecg), ("inf_ppg.csv", ppg), ("inf_gsr.csv", gsr), ("pixart.csv", pix)]:
            n = max(len(v) for v in sig.values())
            pd.DataFrame({k: np.pad(v, (0, n - len(v)), constant_values=np.nan) for k, v in sig.items()}) \
                .to_csv(d / name, index=False)
        print("wrote", d)


if __name__ == "__main__":
    main()
