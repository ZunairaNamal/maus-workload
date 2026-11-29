"""Figures for the README."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .preprocess import clean, detect_beats

plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, GREY, RED = "#2a6fdb", "#9aa0a6", "#d93025"


def plot_filtering(x, fs, path, seconds=8, title="ECG"):
    """Raw vs band-passed signal with detected R peaks."""
    n = int(seconds * fs)
    xc = clean("ecg", x, fs)
    peaks = detect_beats("ecg", xc, fs)
    peaks = peaks[peaks < n]
    t = np.arange(n) / fs
    fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
    ax[0].plot(t, x[:n], color=GREY, lw=0.8)
    ax[0].set_title(f"{title}: raw signal")
    ax[1].plot(t, xc[:n], color=BLUE, lw=0.8)
    ax[1].plot(peaks / fs, xc[peaks], "o", color=RED, ms=4)
    ax[1].set_title("Band-pass filtered (0.5-40 Hz, zero-phase Butterworth), detected R peaks in red")
    ax[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_feature_by_level(df_raw, feature, path, ylabel):
    """Per-subject mean of one feature at each N-back level (raw units)."""
    m = df_raw.groupby(["subject", "nback"])[feature].mean().unstack()
    levels = list(m.columns)
    fig, ax = plt.subplots(figsize=(5, 4))
    for _, row in m.iterrows():
        ax.plot(levels, row.values, color=GREY, lw=0.8, alpha=0.7)
    ax.plot(levels, m.mean().values, color=BLUE, lw=2.5, marker="o", label="mean across subjects")
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{l}-back" for l in levels])
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_results(res, path, chance):
    best = res.loc[res.groupby("features")["balanced_acc_mean"].idxmax()]
    best = best.sort_values("balanced_acc_mean")
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(best) + 1.2))
    ax.barh(best["features"], best["balanced_acc_mean"], xerr=best["balanced_acc_std"],
            color=BLUE, alpha=0.85, capsize=3)
    ax.axvline(chance, color=RED, ls="--", lw=1, label=f"chance ({chance:.0%})")
    ax.set_xlim(0, 1)
    ax.set_xlabel("balanced accuracy, leave-one-subject-out (mean ± SD across subjects)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(cm, class_names, path, title):
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
