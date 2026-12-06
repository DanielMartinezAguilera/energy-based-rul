# Data: NASA C-MAPSS

This project uses the **C-MAPSS** turbofan engine degradation dataset (Saxena, Goebel, Simon and Eklund, 2008), published by the NASA Prognostics Center of Excellence. The data are public but are **not redistributed** in this repository.

Download them with:

```bash
python scripts/download_data.py
```

The script tries the official NASA archive first and falls back to a public GitHub mirror of the same text files. It leaves 12 files in `data/CMaps/`:

| File | Content |
|---|---|
| `train_FD00X.txt` | run-to-failure trajectories (engine, cycle, 3 operating settings, 21 sensors) |
| `test_FD00X.txt` | trajectories truncated before failure |
| `RUL_FD00X.txt` | true RUL at the last observed cycle of each test engine |

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 | 1 (HPC) |
| FD002 | 260 | 259 | 6 | 1 (HPC) |
| FD003 | 100 | 100 | 1 | 2 (HPC, fan) |
| FD004 | 249 | 248 | 6 | 2 (HPC, fan) |

To use another location, pass `--data-dir PATH` to the pipeline.

**Reference:** A. Saxena, K. Goebel, D. Simon and N. Eklund (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *International Conference on Prognostics and Health Management (PHM 2008)*. https://doi.org/10.1109/PHM.2008.4711414
