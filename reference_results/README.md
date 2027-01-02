# Reference results

Outputs of the full reference run (all four subsets, 5 seeds), used to check reproducibility:

| File | Content |
|---|---|
| `metrics_summary.csv` | test metrics per subset and configuration (mean and std across seeds; true RUL capped at 125, plus uncapped values and cross-validation RMSE) |
| `metrics_all_seeds.csv` | the same metrics for every seed |
| `supplementary_persistence.csv` | sensitivity of the instability alarm to the persistence P (`scripts/supplementary_analyses.py`) |
| `supplementary_branches.csv` | initial convexity vs. degradation branch, Fisher's exact test (`scripts/supplementary_analyses.py`) |
| `intervals_train_cv.csv` | 90 % RUL intervals, cross-validated on train: coverage, width and interval score of each method (`scripts/evaluate_intervals.py`) |
| `intervals_test.csv` | the same on the official test sets, with a 95 % confidence interval for the coverage |
| `intervals_test_by_true_rul.csv` | test coverage by band of true RUL; `late` counts engines that had fewer cycles left than the lower limit |
| `healthy_state_sensors.csv` | N-CMAPSS: spread of each sensor in the first flights of the test engines, and share explained by the flight conditions, before and after subtracting the healthy state (`scripts/evaluate_healthy_state.py`) |
| `healthy_state_signatures.csv` | N-CMAPSS: mean change of each sensor in the last 5 flights of each test engine, in healthy standard deviations |

A fresh `python scripts/reproduce.py` with the versions in `requirements.txt` writes the same tables to `results/`.
