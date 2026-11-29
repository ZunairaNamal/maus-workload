# Estimating Mental Workload from Multimodal Physiological Signals

Classifying mental workload (low vs. high) from ECG, fingertip and wrist PPG, and skin conductance (GSR), using the open MAUS dataset (N-back task, 22 participants).

Heart rate, pulse and skin conductance all change when we concentrate hard, and wearable sensors can now record these signals outside the lab. I wanted to find out how much they actually reveal about mental workload, and which sensors are worth using. The question matters wherever people operate demanding technology, from clinical devices to robotic systems, because an overloaded operator is more likely to make mistakes. The project was also a chance to apply the full biosignal processing chain, from filtering and beat detection to machine learning, to real recordings from many participants.

## Dataset

**MAUS** (Beh, Wu & Wu, 2021): 22 participants performed 0-back, 2-back and 3-back tasks (two 5-minute trials each) while ECG, GSR and fingertip PPG were recorded with a ProComp Infiniti (256 Hz) and wrist PPG with a PixArt watch (100 / 102.5 Hz).

- Data: [IEEE DataPort](https://ieee-dataport.org/open-access/maus-dataset-mental-workload-assessment-n-back-task-using-wearable-sensor) (open access, free account needed). The data is not included in this repository.
- Paper: [arXiv:2111.02561](https://arxiv.org/abs/2111.02561)

## Method

```
raw signals ──► filtering ──► beat / response detection ──► 60 s windows ──► features
           ──► per-subject z-scoring ──► classifier ──► leave-one-subject-out evaluation
```

1. **Filtering** (zero-phase Butterworth, order 4): ECG band-pass 0.5–40 Hz, PPG band-pass 0.5–8 Hz, GSR low-pass 1 Hz.
2. **Beat detection**: R peaks from the QRS energy envelope (5–15 Hz band, squared, 100 ms moving average; a simplified Pan-Tompkins approach) and systolic peaks (PPG); implausible inter-beat intervals (outside 300–2000 ms or >20 % from the local median) are removed.
3. **Windowing**: 60 s windows with 30 s step; the first 5 s of each trial are skipped.
4. **Features**
   - HRV, time domain: mean IBI, mean HR, SDNN, RMSSD, pNN50
   - HRV, frequency domain: LF (0.04–0.15 Hz), HF (0.15–0.40 Hz), LF/HF (IBI series resampled at 4 Hz, Welch PSD)
   - GSR: tonic level (mean, slope, SD), phasic responses (rate, mean amplitude)
5. **Normalisation**: every feature is z-scored within each participant, so the model learns each person's change with workload rather than differences between people.
6. **Classification**: logistic regression and random forest (balanced class weights), for each modality alone and fused.
7. **Evaluation**: leave-one-subject-out (LOSO) cross-validation, reporting balanced accuracy and macro F1 (mean ± SD across held-out participants). Tasks: binary (0-back vs. 2/3-back) and three-class (0 / 2 / 3-back).

## Results

Leave-one-subject-out evaluation on all 22 participants, 1086 windows (362 per N-back level). Scores are mean ± SD across held-out participants; the best of the two classifiers is shown for each sensor set. Full tables: `results/results_binary.csv`, `results/results_three_class.csv`.

| Sensors | Binary: balanced acc. (%) | Binary: macro F1 (%) | Three-class: balanced acc. (%) | Three-class: macro F1 (%) |
|---|---|---|---|---|
| All combined | **71.5 ± 14.3** | **71.7 ± 14.8** | 52.9 ± 12.9 | 52.4 ± 13.3 |
| ECG + GSR | 71.3 ± 14.3 | 71.0 ± 14.6 | **53.6 ± 12.9** | **53.1 ± 12.6** |
| Fingertip PPG | 70.1 ± 12.9 | 68.9 ± 12.4 | 47.6 ± 11.5 | 47.1 ± 11.4 |
| ECG | 69.2 ± 12.4 | 68.0 ± 12.0 | 46.4 ± 9.5 | 45.8 ± 9.4 |
| GSR | 67.4 ± 16.6 | 67.0 ± 17.1 | 50.5 ± 15.0 | 50.1 ± 15.2 |
| Wrist PPG | 62.5 ± 11.1 | 62.4 ± 11.4 | 41.2 ± 11.9 | 40.5 ± 11.4 |

Chance level is 50 % for the binary task and 33 % for the three-class task.

![Binary results](results/figures/results_binary.png)
![Three-class results](results/figures/results_three_class.png)
![Confusion matrix, binary](results/figures/confusion_binary.png)
![ECG filtering and R-peak detection](results/figures/ecg_filtering.png)
![Heart rate by N-back level](results/figures/hr_by_level.png)
![Skin conductance level by N-back level](results/figures/scl_by_level.png)

**Comparison with the published baseline.** Beh et al. report binary LOSO accuracies of 71.6 % (ECG), 66.7 % (fingertip PPG) and 59.9 % (wrist PPG), using a linear SVM on 2-minute windows. This project uses 60 s windows, logistic regression and random forest, and balanced accuracy instead of plain accuracy. Because two thirds of the windows are high workload, a classifier that always predicts "high" already reaches 66.7 % plain accuracy but only 50 % balanced accuracy, so the two metrics are not directly interchangeable. The ranking of the sensors is the same in both studies, with the wrist PPG weakest.

Combining all sensors gave the best binary result (71.5 % balanced accuracy), only slightly above fingertip PPG alone (70.1 %). ECG and fingertip PPG performed almost equally, which is expected because both measure the same heartbeats. The wrist PPG lost about 8 percentage points against the fingertip sensor, which shows the cost of moving from a clinical sensor to a consumer-style wearable. Most binary errors are low-workload windows classified as high: 85 % of 2-back and 3-back windows were recognised, but only 58 % of 0-back windows. In the three-class task, skin conductance was the strongest single sensor and ECG + GSR the best combination (53.6 %). The confusion matrix shows that 2-back and 3-back were often mistaken for each other, so the physiological response appears to rise from 0-back to 2-back but changes little between 2-back and 3-back.

## Limitations and next steps

- **Small and homogeneous sample.** MAUS has 22 participants, 20 of them male, all graduate students of about the same age. Results may not generalise to other groups, such as surgeons or older users.
- **Laboratory task.** The N-back task isolates working memory load. Real clinical or robotic tasks combine cognitive, physical and time pressure, and movement adds noise, especially to wrist PPG.
- **Temporal resolution.** 60 s windows cannot follow fast changes in workload, and shorter windows make HRV features less reliable.
- **Large differences between people.** The standard deviation across held-out participants is 11 to 17 percentage points, so the model works well for some people and poorly for others.
- **Labels from task difficulty.** Workload is defined by the N-back level, not by what each participant experienced. The subjective ratings included in MAUS could serve as an alternative label.

**Next steps:** use the subjective ratings as labels, test shorter windows and per-person calibration, add eye-tracking and pupil features, and evaluate the pipeline on a surgical or robot teleoperation training task.

## Run it

```bash
pip install -r requirements.txt
python run.py --data path/to/MAUS/Data/Raw_data --task binary
python run.py --data path/to/MAUS/Data/Raw_data --task three_class
```

Outputs go to `results/`: the feature table, a results table per task and figures.

To check the pipeline without the real data:

```bash
python -m tests.make_synthetic --out synthetic_data --subjects 4
python run.py --data synthetic_data --out results_synthetic
```

## Project structure

```
run.py                 command-line entry point
src/data.py            loading the MAUS files
src/preprocess.py      filters, beat detection, interval cleaning
src/features.py        HRV and GSR features per window
src/dataset.py         feature table, per-subject normalisation, labels
src/evaluate.py        models and leave-one-subject-out evaluation
src/plots.py           figures
tests/make_synthetic.py  fake data in MAUS format for testing
```

## Reference

W.-K. Beh, Y.-H. Wu, A.-Y. Wu, "MAUS: A Dataset for Mental Workload Assessment on N-back Task Using Wearable Sensor," arXiv:2111.02561, 2021.
