"""Estimate mental workload from ECG, PPG and skin conductance (MAUS dataset).

Usage:
    python run.py --data path/to/MAUS/Data/Raw_data --task binary
    python run.py --data path/to/MAUS/Data/Raw_data --task three_class
"""
import argparse
from pathlib import Path

from src.data import FS_INFINITI, available_subjects, load_subject
from src.dataset import build_feature_table, make_labels, normalize_within_subject
from src.evaluate import run_all
from src import plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing the subject folders (002, 003, ...)")
    ap.add_argument("--task", choices=["binary", "three_class"], default="binary")
    ap.add_argument("--win", type=float, default=60, help="window length in seconds")
    ap.add_argument("--step", type=float, default=30, help="window step in seconds")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    subjects = available_subjects(args.data)
    if not subjects:
        raise SystemExit(f"No subject folders found in {args.data}")

    print("1/4 extracting features ...")
    raw = build_feature_table(args.data, args.win, args.step)
    raw.to_csv(out / "features_raw.csv", index=False)

    print("2/4 normalising within subject ...")
    df = normalize_within_subject(raw)
    y = make_labels(df, args.task)

    print("3/4 leave-one-subject-out evaluation ...")
    res, cms = run_all(df, y)
    res.to_csv(out / f"results_{args.task}.csv", index=False)
    print(res.round(3).to_string(index=False))

    print("4/4 figures ...")
    chance = 0.5 if args.task == "binary" else 1 / 3
    plots.plot_results(res, out / "figures" / f"results_{args.task}.png", chance)
    best = res.iloc[0]
    names = ["low (0-back)", "high (2/3-back)"] if args.task == "binary" else ["0-back", "2-back", "3-back"]
    plots.plot_confusion(cms[(best["features"], best["model"])], names,
                         out / "figures" / f"confusion_{args.task}.png",
                         f"{best['features']} + {best['model']}")

    first = load_subject(args.data, subjects[0])
    if "ecg" in first:
        trial = next(iter(first["ecg"]["trials"]))
        plots.plot_filtering(first["ecg"]["trials"][trial], FS_INFINITI,
                             out / "figures" / "ecg_filtering.png",
                             title=f"ECG, subject {subjects[0]}")
    if "ecg__mean_hr" in raw:
        plots.plot_feature_by_level(raw, "ecg__mean_hr", out / "figures" / "hr_by_level.png", "heart rate (bpm)")
    if "gsr__scl_mean" in raw:
        plots.plot_feature_by_level(raw, "gsr__scl_mean", out / "figures" / "scl_by_level.png",
                                    "skin conductance level")
    print(f"done, results in {out}/")


if __name__ == "__main__":
    main()
