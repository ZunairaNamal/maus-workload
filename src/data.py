"""Loading the MAUS dataset.

Expected layout after extracting the MAUS zip from IEEE DataPort
(https://ieee-dataport.org/open-access/maus-dataset-mental-workload-assessment-n-back-task-using-wearable-sensor):

    <data_dir>/
        002/
            inf_ecg.csv    ECG, ProComp Infiniti, 256 Hz
            inf_ppg.csv    fingertip PPG, ProComp Infiniti, 256 Hz
            inf_gsr.csv    skin conductance (GSR), ProComp Infiniti, 256 Hz  (name may differ, see GSR_NAMES)
            pixart.csv     wrist PPG, PixArt watch, 100 or 102.5 Hz
        003/
        ...

Each CSV has one column per N-back trial:
    'Trial 1:0back', 'Trial 2:2back', 'Trial 3:3back',
    'Trial 4:2back', 'Trial 5:3back', 'Trial 6:0back'
Each trial lasts about 5 minutes.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SUBJECTS = ["002", "003", "004", "005", "006", "008", "010", "011", "012", "013", "014",
            "015", "016", "017", "018", "019", "020", "021", "022", "023", "024", "025"]

TRIALS = ["Trial 1:0back", "Trial 2:2back", "Trial 3:3back",
          "Trial 4:2back", "Trial 5:3back", "Trial 6:0back"]

# N-back level of each trial (0, 2 or 3). Higher N means higher mental workload.
TRIAL_LEVEL = {t: int(t.split(":")[1][0]) for t in TRIALS}

FS_INFINITI = 256.0
GSR_NAMES = ["inf_gsr.csv", "inf_GSR.csv", "gsr.csv"]


def pixart_fs(subject: str) -> float:
    """The wrist sensor ran at 100 Hz for the first five subjects and 102.5 Hz afterwards
    (as in the authors' baseline code)."""
    return 100.0 if SUBJECTS.index(subject) < 5 else 102.5


def _read_trials(path: Path) -> dict:
    df = pd.read_csv(path)
    out = {}
    for t in TRIALS:
        if t in df.columns:
            x = pd.to_numeric(df[t], errors="coerce").to_numpy(dtype=float)
            out[t] = x[~np.isnan(x)]          # trials can have different lengths (NaN padding)
    return out


def load_subject(data_dir, subject: str) -> dict:
    """Return {modality: {"fs": float, "trials": {trial_name: 1-D array}}} for one subject.

    Modalities that are missing on disk are simply left out."""
    sdir = Path(data_dir) / subject
    files = {"ecg": ("inf_ecg.csv", FS_INFINITI),
             "ppg_finger": ("inf_ppg.csv", FS_INFINITI),
             "ppg_wrist": ("pixart.csv", pixart_fs(subject))}
    for name in GSR_NAMES:
        if (sdir / name).exists():
            files["gsr"] = (name, FS_INFINITI)
            break

    data = {}
    for modality, (fname, fs) in files.items():
        if (sdir / fname).exists():
            data[modality] = {"fs": fs, "trials": _read_trials(sdir / fname)}
    return data


def available_subjects(data_dir) -> list:
    return [s for s in SUBJECTS if (Path(data_dir) / s).is_dir()]
