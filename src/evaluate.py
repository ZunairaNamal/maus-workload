"""Leave-one-subject-out (LOSO) evaluation.

LOSO trains on all subjects but one and tests on the held-out subject, repeated for every
subject. It answers the practical question: does the model work on a person it has never
seen? Mixing windows from the same person into train and test would inflate the scores,
because overlapping windows from one trial are very similar.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def models(seed=0):
    return {
        "logreg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random_forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                              class_weight="balanced", random_state=seed)),
    }


def feature_sets(columns):
    """Single modalities plus fusions of the modalities that are present."""
    mods = sorted({c.split("__")[0] for c in columns if "__" in c})
    sets = {m: [c for c in columns if c.startswith(m + "__")] for m in mods}
    if "ecg" in mods and "gsr" in mods:
        sets["ecg+gsr"] = sets["ecg"] + sets["gsr"]
    if len(mods) > 1:
        sets["all"] = [c for c in columns if "__" in c]
    return sets


def loso(df, y, cols, model):
    """Return per-subject scores and the pooled confusion matrix."""
    subjects = df["subject"].to_numpy()
    X = df[cols].to_numpy(dtype=float)
    labels = np.unique(y)
    per_subject, cm = [], np.zeros((len(labels), len(labels)), dtype=int)
    for s in np.unique(subjects):
        test = subjects == s
        if len(np.unique(y[~test])) < len(labels):
            continue
        model.fit(X[~test], y[~test])
        pred = model.predict(X[test])
        per_subject.append({"subject": s,
                            "balanced_acc": balanced_accuracy_score(y[test], pred),
                            "macro_f1": f1_score(y[test], pred, average="macro")})
        cm += confusion_matrix(y[test], pred, labels=labels)
    return pd.DataFrame(per_subject), cm


def run_all(df, y):
    rows, cms = [], {}
    for set_name, cols in feature_sets(df.columns).items():
        for model_name, model in models().items():
            ps, cm = loso(df, y, cols, model)
            rows.append({"features": set_name, "model": model_name, "n_features": len(cols),
                         "balanced_acc_mean": ps["balanced_acc"].mean(),
                         "balanced_acc_std": ps["balanced_acc"].std(),
                         "macro_f1_mean": ps["macro_f1"].mean(),
                         "macro_f1_std": ps["macro_f1"].std()})
            cms[(set_name, model_name)] = cm
    res = pd.DataFrame(rows).sort_values("balanced_acc_mean", ascending=False).reset_index(drop=True)
    return res, cms
