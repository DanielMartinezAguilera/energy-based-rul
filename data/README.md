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

# Data: NASA N-CMAPSS

Complete flights at one reading per second until failure (Arias Chao, Kulkarni, Goebel and Fink, 2021). The nine usable files take about 26 GB, so they are not committed either.

1. Download the subsets. NASA's own link did not work in December 2026 (access denied); the files used here come from [this copy](https://github.com/nuhasa20/Final-Year-Project/releases/tag/ncmapss-ds01-ds08), with one zip per subset. Its DS08d is truncated and cannot be opened.
2. Unzip them in any folder.
3. Summarise them with `scripts/summarise_ncmapss.py`. The tables go to `data/N-CMAPSS/`:

| File | Content |
|---|---|
| `DSxx_flights.parquet` | one row per flight: duration, flight class, RUL and averages of the conditions and sensors |
| `DSxx_minutes.parquet` | one row per minute of flight: averages of the conditions and sensors |
| `DSxx_wear.parquet` | true wear of each module per flight, **only for evaluation** |
| `DSxx_facts.json` | engines, flights, lives and worn modules, to compare with the publication |

**Reference:** M. Arias Chao, C. Kulkarni, K. Goebel and O. Fink (2021). Aircraft engine run-to-failure dataset under real flight conditions for prognostics and diagnostics. *Data*, 6(1), 5. https://doi.org/10.3390/data6010005
