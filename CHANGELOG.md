# Changelog

**English** | [العربية](CHANGELOG.ar.md)

All notable changes to this repository, newest first.

## 2026-11-27 overhaul

A full review of the project. Each item below was checked against the code and data in this repository.

### What was wrong

- SMOTE was applied before the train/test split, leaking synthetic copies of test rows into training.
- The duration feature (known only after the call) was used as a predictor.
- The pdays value 999 was treated as a real number of days.
- The decision threshold was not tied to campaign economics.

### What was fixed

- Leakage removed: SMOTE no longer runs before the split, duration dropped.
- pdays = 999 decoded as 'never contacted before'.
- Honest held-out result: ROC-AUC 0.814, PR-AUC 0.495 (baseline 0.113).
- Top-decile lift 4.74x.
- Threshold chosen from call cost versus subscription value.

### What was removed

- The leaky features and the pre-split SMOTE.

### What was added

- Time-split analysis showing how much value survives on a later period.
- Model comparison, calibration, decile lift and PCA figures.
- src/pipeline.py, requirements.txt, docs/methodology.md, metrics.json.
- English and Arabic README with a language switch.

## Original version

Initial version (2026-02-22): a README and a notebook with the dataset.
