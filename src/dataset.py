"""Build the window-level feature table for all subjects."""
import numpy as np
import pandas as pd

from .data import TRIALS, TRIAL_LEVEL, available_subjects, load_subject
from .features import extract_trial


def build_feature_table(data_dir, win_s=60, step_s=30, verbose=True):
    """One row per (subject, trial, window). Columns are '<modality>__<feature>'."""
    rows = []
    for subj in available_subjects(data_dir):
        sdata = load_subject(data_dir, subj)
        if verbose:
            print(f"subject {subj}: modalities {sorted(sdata)}")
        per_trial = {}
        for modality, m in sdata.items():
            for trial, x in m["trials"].items():
                feats = extract_trial(modality, x, m["fs"], win_s, step_s)
                for w, f in enumerate(feats):
                    key = (trial, w)
                    per_trial.setdefault(key, {})
                    if f is not None:
                        per_trial[key].update({f"{modality}__{k}": v for k, v in f.items()})
        for (trial, w), feats in per_trial.items():
            rows.append({"subject": subj, "trial": trial, "window": w,
                         "nback": TRIAL_LEVEL[trial], **feats})
    df = pd.DataFrame(rows)
    order = {t: i for i, t in enumerate(TRIALS)}
    df = df.sort_values(["subject", "trial", "window"], key=lambda c: c.map(order) if c.name == "trial" else c)
    return df.reset_index(drop=True)


def normalize_within_subject(df):
    """z-score every feature within each subject.

    Resting heart rate and skin conductance differ a lot between people. Normalising per
    subject removes those baseline differences, so the classifier learns how each person's
    physiology changes with workload rather than who the person is."""
    feat_cols = [c for c in df.columns if "__" in c]
    out = df.copy()
    grouped = out.groupby("subject")[feat_cols]
    out[feat_cols] = (out[feat_cols] - grouped.transform("mean")) / grouped.transform("std").replace(0, np.nan)
    return out


def make_labels(df, task="binary"):
    """binary: 0-back = low workload (0), 2-/3-back = high workload (1).
    three_class: 0-back, 2-back, 3-back as classes 0, 1, 2."""
    if task == "binary":
        return (df["nback"] > 0).astype(int).to_numpy()
    return df["nback"].map({0: 0, 2: 1, 3: 2}).to_numpy()
