# Reference results

Outputs of the full reference run (all four subsets, 5 seeds), used to check reproducibility:

| File | Content |
|---|---|
| `metrics_summary.csv` | test metrics per subset and configuration (mean and std across seeds; true RUL capped at 125, plus uncapped values and cross-validation RMSE) |
| `metrics_all_seeds.csv` | the same metrics for every seed |
| `supplementary_persistence.csv` | sensitivity of the instability alarm to the persistence P (`scripts/supplementary_analyses.py`) |
| `supplementary_branches.csv` | initial convexity vs. degradation branch, Fisher's exact test (`scripts/supplementary_analyses.py`) |

A fresh `python scripts/reproduce.py` with the versions in `requirements.txt` writes the same tables to `results/`.
