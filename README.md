# Energy-Based Health Diagnosis of Turbofan Engines

**Gaussian-Bernoulli Restricted Boltzmann Machines, exact maximum likelihood and statistical physics for prognostics on NASA C-MAPSS.**

[![CI](https://github.com/DanielMartinezAguilera/energy-based-rul/actions/workflows/ci.yml/badge.svg)](https://github.com/DanielMartinezAguilera/energy-based-rul/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![Dependencies](https://img.shields.io/badge/deps-numpy%20%7C%20scipy%20%7C%20scikit--learn-lightgrey)

This repository contains the code and the thesis of my Master's thesis in data science. The question it asks is whether an energy-based generative model can give a **physically interpretable** health indicator and an **early-warning criterion** for turbofan engine degradation, and how much it really adds to remaining-useful-life (RUL) prediction.

The approach treats a Gaussian-Bernoulli RBM as a statistical-physics system. Its **free energy** is the health indicator, its **gradient** is a restoring force and the **Hessian of the free energy** measures the stiffness of the "healthy well". When the well loses convexity, the engine has entered an unstable region. Everything, including the partition function, is computed **exactly** in plain NumPy, with no deep-learning framework.

<p align="center"><img src="figures/fd001_latent_map.png" width="90%"><br>
<em>The latent units of the GB-RBM switch on one after another as an engine degrades: they behave as successive degradation states.</em></p>

## Key results

**RUL on the official test sets** (RMSE in cycles, true RUL capped at 125; mean ± std over 5 seeds):

| Configuration | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Raw sensors | 21.44 | 16.46 | 20.09 | 18.89 |
| Sensors referenced to each engine's start | 11.59 | 13.00 | 12.34 | 12.08 |
| … + harmonic energy (control, M = 0) | 10.22 | 11.89 | 11.85 | 11.45 |
| GB-RBM features only | 18.27 ± 0.79 | 17.25 ± 0.57 | 16.45 ± 1.99 | 15.96 ± 0.80 |
| **Hybrid (proposed)** | **10.50 ± 0.36** | **11.46 ± 0.10** | **11.40 ± 0.20** | **11.40 ± 0.05** |
| *DCNN, Li et al. (2018), for reference* | *12.61* | *22.36* | *12.64* | *23.31* |

Published results use different protocols (capping, windows, normalisation), so the last row is indicative only.

**Main findings**

- **Early warning without labels.** The loss-of-convexity criterion, λ_min(H_F) ≤ 0 for 5 consecutive cycles, never sees the RUL. On the single-fault-mode subsets it fires in every training engine with a **median lead time of 73 cycles (FD001) and 63 cycles (FD002)**, with only 3 and 4 false alarms in the healthy phase.
- **Honest ablation.** Paired Wilcoxon tests with Holm correction and bootstrap CIs show that most of the accuracy comes from the **per-engine reference and the healthy-state calibration**. A simple harmonic control (M = 0) stays within half a cycle of the hybrid model, and beats it on FD001. The distinctive value of the energy model is **physical interpretability**: degradation states, a stiffness spectrum and an unsupervised instability alarm.
- **An interval, not only a number** (added after the thesis). Each prediction comes with a 90 % interval, calibrated by whole engines. On the test sets it contains the true RUL of **93 to 95 % of the engines** ([details](#prediction-intervals)).
- **Exact training.** The partition function, log-likelihood and gradient are computed exactly by block enumeration of the 2^M latent states (up to M = 20). This makes it possible to measure the bias of Contrastive Divergence: CD-1, CD-10 and PCD-1 never reach the exact maximum-likelihood solution.
- **Two fault modes, two branches.** In FD003/FD004 the healthy state sits close to a branching point between fault modes. The curvature reveals that structure.

<p align="center"><img src="figures/g1_ablation.png" width="95%"><br>
<em>Ablation study on the four subsets (test RMSE and NASA Score).</em></p>

<p align="center"><img src="figures/fd001_instability_criterion.png" width="95%"><br>
<em>Instability criterion as an alarm on FD001: lead time in train and alarm rate by true RUL in test.</em></p>

## Method

```
C-MAPSS sensors ──► regime identification ──► healthy-state calibration (ZCA-cor whitening per regime)
                                                        │
                                                        ▼
               GB-RBM trained by EXACT maximum likelihood (L-BFGS, exact log Z)
               model selection: exact validation NLL + one-standard-error rule
                                                        │
                ┌───────────────────────────────────────┼───────────────────────────────────┐
                ▼                                       ▼                                   ▼
  Health Indicator HI = F(v_t) − F(v_0)    Hessian spectrum λ_min(H_F)        latent states p(h | v_t)
  (free-energy increase)                   → loss-of-convexity alarm          → degradation modes
                └───────────────────────────────────────┼───────────────────────────────────┘
                                                        ▼
              Hybrid regressor (gradient boosting, grouped CV by engine, 5 seeds) ──► RUL
```

1. **Calibration.** Operating regimes are identified exactly by rounding the three operating settings. Each sensor is standardised and **whitened (ZCA-cor) with the first 30 cycles** of each training engine, per regime. The healthy state then has identity covariance, which is exactly the σ = 1 assumption of the model.
2. **GB-RBM.** With unit visible variance, the model is a mixture of 2^M Gaussians with identity covariance. Its free energy F(v) = ½‖v − a‖² − Σ_j ln(1 + e^{x_j(v)}) splits into a harmonic confinement term and a latent term.
3. **Physics.** On a causal EWMA-filtered state:
   - the Health Indicator is HI = F(v_t) − F(v_0);
   - the restoring force is −∇F;
   - the Hessian H_F = I − W Λ(v) Wᵀ obeys a **fluctuation-response relation**;
   - the spectral bound λ_min ≥ 1 − s²_max/4 holds.
4. **Regression.** A gradient-boosting regressor on engine-referenced sensors plus the GB-RBM quantities:
   - hyperparameters are chosen by cross-validation grouped by engine, on train only;
   - evaluation uses the last cycle of each test engine.
5. **Analysis.**
   - Ablation: raw sensors, referenced sensors, harmonic control, GB-RBM only, hybrid.
   - Statistical tests on the ablation results.
   - Permutation importance.
   - Degradation signatures.
   - Sensitivity to the calibration and filtering choices.

**Every equation is verified numerically** on each subset before it is used: gradient and Hessian against finite differences, partition function against numerical integration, block against direct enumeration, exact NLL gradient, fluctuation-response relation, spectral bound and exact sampler. The results are in `results/FD00X/03_equation_checks.json`.

## Prediction intervals

*Added after the thesis. The predicted RUL does not change.*

"40 cycles left" is hard to act on without knowing whether that means 35 to 45 or 10 to 70. The model therefore also returns a lower and an upper limit, built from the errors it makes on engines it has not seen:

1. **Honest errors.** The training engines are split into five groups. Each group is predicted by a model trained on the other four.
2. **One engine, one vote.** Consecutive cycles of an engine have almost the same error, so they are not independent evidence. Every engine weighs the same, however long it lived ([hierarchical conformal prediction](https://arxiv.org/abs/2306.06342)).
3. **Limits by band.** The errors are small close to failure and large in mid-life, so the limits are computed separately for each band of predicted RUL.

<p align="center"><img src="figures/rul_intervals.png" width="95%"><br>
<em>Left: 90 % interval of each FD001 test engine. Right: share of test engines inside their interval.</em></p>

| Test set (hybrid model, seed 0) | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Engines inside the 90 % interval | 94 / 100 | 240 / 259 | 93 / 100 | 235 / 248 |
| Coverage (95 % CI) | 94 % (88–97) | 93 % (89–95) | 93 % (86–97) | 95 % (91–97) |
| Mean width (cycles) | 34.3 | 35.8 | 32.3 | 37.5 |
| Mean width, harmonic control (M = 0) | 39.1 | 36.8 | 34.6 | 38.3 |

- **The method was chosen on the training engines only.** Limits by band had the best interval score in cross-validation: 9 % better than one constant width. Conformalized quantile regression was 10 % worse than the constant width.
- **The width follows the risk.** For engines with less than 25 cycles left the interval is 15 to 23 cycles wide; with 75 to 100 cycles left, 43 to 51.
- **Weakest zone: 75 to 100 cycles left.** There the interval holds for 115 of 130 engines (88 %), and 9 of them had fewer cycles left than the lower limit. Over all the test engines this dangerous miss happens in 21 of 707 (3 %).
- **The energy model is not clearly better here either.** Its intervals are 2 to 12 % narrower than those of the harmonic control at a similar coverage, but on FD001 the control has the better interval score on test.

**What the 90 % means.** It is an average over engines like the ones in training. It is not a promise for one given engine or for a new failure mode. It is also approximate: the final model is refitted on all the training engines, and the calibration assumes that an engine can be observed at any cycle after the first quarter of its life. An upper limit of 125 means "125 cycles or more", because the RUL is capped there.

`python scripts/evaluate_intervals.py` reproduces the tables (`reference_results/intervals_*.csv`) and the figure.

## Repository structure

```
energy-based-rul/
├── src/energy_rul/
│   ├── config.py          # all settings (CFG), constants, logging, cache fingerprints
│   ├── data.py            # C-MAPSS reader, regimes, healthy-state calibration and whitening
│   ├── gbrbm.py           # GB-RBM: exact log Z and moments, exact-ML (L-BFGS) and CD/PCD training, model selection
│   ├── verification.py    # numerical verification of every equation
│   ├── physics.py         # free energy, Hessian spectrum, Health Indicator, features, instability alarm
│   ├── regression.py      # hybrid regressor, grouped CV, metrics, statistical tests, permutation importance
│   ├── plots.py           # all figures
│   ├── pipeline.py        # full study of one subset
│   ├── report.py          # global summary and self-contained HTML report
│   └── cli.py             # command-line interface
├── src/rul_core/          # production core: units, cycles, conditions and sensors; no dataset names
│   ├── spec.py            # SystemSpec: description of the monitored system
│   ├── healthy.py         # healthy state, for discrete or continuous operating conditions
│   ├── features.py        # features, through the thesis functions
│   ├── training.py        # training procedure of the thesis, for any system
│   ├── intervals.py       # prediction intervals
│   ├── model.py           # versioned model on disk, with checksums
│   └── predictor.py       # prediction for one unit
├── src/rul_adapters/      # one module per data source: C-MAPSS and N-CMAPSS (with its SQL)
├── src/rul_service/       # FastAPI app: serves whichever saved model it is given
├── models/FD001/          # frozen model served by the API (versioned, with checksums)
├── examples/              # three FD001 test engines as ready-to-send API requests
├── tests/                 # pytest: parity with the thesis, causality, API contract, a second system
├── scripts/
│   ├── download_data.py         # fetches C-MAPSS into data/CMaps/
│   ├── export_model.py          # trains once and freezes the model for the API
│   ├── evaluate_intervals.py    # coverage and width of the prediction intervals
│   ├── summarise_ncmapss.py     # N-CMAPSS files -> one row per flight and per minute
│   ├── evaluate_healthy_state.py  # healthy state of N-CMAPSS against the flight conditions
│   ├── smoke_test.py            # checks a running API with a real prediction
│   ├── reproduce.py             # runs the whole study (no install needed)
│   └── supplementary_analyses.py
├── Dockerfile             # image of the API
├── .github/workflows/     # CI: lint, tests and Docker image on every pull request
├── data/README.md         # dataset description (data are not committed)
├── figures/               # figures used in this README
├── reference_results/     # metrics produced by the reference run
└── thesis/
    ├── GBRBM_thesis_EN.pdf        # thesis (English translation)
    ├── GBRBM_thesis_ES.pdf        # thesis (original, Spanish)
    └── latex/                     # LaTeX source of the English version (LuaLaTeX)
```

## Quick start

```bash
git clone https://github.com/DanielMartinezAguilera/energy-based-rul.git
cd energy-based-rul
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py                       # NASA C-MAPSS -> data/CMaps/

python scripts/reproduce.py --quick                   # 1-2 minute smoke test of the whole pipeline
python scripts/reproduce.py                           # full study (all subsets, 5 seeds)
```

You can also install the package with `pip install -e .` and run `energy-rul` or `python -m energy_rul`, which accept the same options.

| Option | Effect |
|---|---|
| `--datasets FD001 FD003` | process only some subsets |
| `--quick` | reduced settings, writes to `results_quick/` |
| `--refigures` | redraw all figures from saved results, without retraining |
| `--summary-only` | rebuild the global summary and the HTML report |
| `--no-cache` | retrain everything even if cached models exist |
| `--data-dir`, `--results-dir` | custom locations |

**Runtime.** Measured on a CPU with one core per process:

| FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|
| ~10 min | ~35 min | ~13 min | ~41 min |

You can run the subsets in parallel, one per terminal with `--datasets FDxxx`, and finish with `--summary-only`. Trained models are cached in `results/FD00X/cache/`, so an interrupted run resumes where it stopped.

**Reproducibility.** Seeds are fixed. With the versions in `requirements.txt`, the full run reproduces `reference_results/metrics_summary.csv`. Other BLAS builds may differ in the last decimals.

## Production service (API)

The thesis model is also served as a REST API. It uses the research code above as a library, unchanged, so the served model computes exactly what the thesis evaluated.

The production code has three layers, so that a new dataset or failure mode does not touch the model:

| Layer | What it knows | To add a new system |
|---|---|---|
| `rul_adapters` | file formats, names of conditions and sensors | write one module |
| `rul_core` | units, cycles, conditions, sensors | nothing |
| `rul_service` | HTTP | nothing: set `MODEL_DIR` to the new model |

A test trains, saves and serves an invented pump with its own sensors to prove it. Another one does the same with an invented wind turbine whose conditions change all the time.

```bash
pip install -r requirements-dev.txt
python scripts/export_model.py        # optional: retrains and re-freezes models/FD001/ (~1 min)
uvicorn rul_service.api:app --app-dir src
# open http://127.0.0.1:8000/docs and try POST /predict with the built-in example
```

| Endpoint | What it does |
|---|---|
| `GET /health` | liveness check and model version |
| `GET /model/info` | sensors, GB-RBM and regressor settings, test metrics, library versions |
| `POST /predict` | whole sensor history of one engine → RUL with its 90 % interval, Health Indicator, λ_min and instability alarm (optionally per cycle) |

**With Docker**, nothing else needs to be installed:

```bash
docker build -t energy-rul-api .
docker run --rm -p 8080:8080 energy-rul-api
# open http://127.0.0.1:8080/docs, or check a real prediction from another terminal:
python scripts/smoke_test.py http://127.0.0.1:8080
```

The image runs as a non-root user, listens on `$PORT` (8080 by default) and reports itself as healthy only when the model is loaded.

**Continuous integration.** GitHub Actions runs on every pull request and on every change to `main`. It lints the production code, runs all the tests with the NASA data, builds the image and checks a real prediction against the running container.

**Guarantees, checked by the tests (`pytest`):**

- **Parity with the thesis.** Serving the 100 FD001 test engines one at a time gives a test RMSE of **10.67**, identical to the reference run (seed 0) in `reference_results/`. `scripts/export_model.py` refuses to save a model that does not reproduce it.
- **Causality.** The prediction at cycle *t* only uses cycles ≤ *t*: truncating the history gives the same value, so the model can be used online as new cycles arrive.
- **Versioned, tamper-evident model.** `models/FD001/system.json` describes the system and the feature settings, and `metadata.json` records the hyperparameters, metrics, library versions and SHA-256 checksums of every file; a corrupted or mismatched file is refused at startup.
- **Input validation.** Missing sensors, gaps in the cycles, unknown operating regimes or too short histories get a clear `422` error instead of a silent wrong answer.

## Next dataset: N-CMAPSS

*Work in progress: the data and the healthy state are ready, the RUL model is not trained on them yet.*

[N-CMAPSS](https://doi.org/10.3390/data6010005) simulates complete flights, second by second, until each engine fails. Its subsets wear out different modules of the engine, so they can show whether the model tells one failure from another.

Each file has 2 to 4 GB. `scripts/summarise_ncmapss.py` reads it in blocks into a temporary DuckDB database and reduces it with [SQL](src/rul_adapters/sql/) to one row per flight and one per minute, in about half a minute:

```bash
pip install -r requirements-data.txt
python scripts/summarise_ncmapss.py --data path/to/the/h5/files --subsets DS01 DS04
```

| Subset | Engines | Flights | Life (flights) | Modules that wear out |
|---|---|---|---|---|
| DS01 | 10 | 894 | 75–100 | high-pressure turbine |
| DS02 | 9 | 648 | 59–89 | high- and low-pressure turbines |
| DS03 | 15 | 1101 | 59–93 | high- and low-pressure turbines |
| DS04 | 10 | 856 | 69–100 | fan |
| DS05 | 10 | 818 | 65–100 | high-pressure compressor |
| DS06 | 10 | 797 | 65–99 | low- and high-pressure compressors |
| DS07 | 10 | 812 | 67–96 | low-pressure turbine |

- **Checked against an independent summary** of the same files ([source](https://github.com/nuhasa20/final-year-project)): same flights and same RUL in every subset, and differences of at most 0.26 % in the averages of the conditions and sensors. That summary uses one reading in ten.
- **The true wear of each module is kept apart.** The files include it because they come from a simulator, but a real engine does not measure it. It goes to its own table, which is only for evaluation, and the function that loads training data refuses to return it.

### What a healthy engine should read

In C-MAPSS an engine flies at a few fixed points, so each one has its own healthy mean. In N-CMAPSS the altitude, speed, throttle and air temperature change all the time, and they move the sensors much more than the wear does. They explain 97 to 100 % of the changes of every sensor between the first flights of an engine.

`rul_core/healthy.py` now learns what each sensor should read in a healthy engine at every moment, with a polynomial of the four conditions. What is left after subtracting it is the sign of wear:

<p align="center"><img src="figures/ncmapss_healthy_state.png" width="95%"><br>
<em>16 test engines that the healthy state has not seen. Top: one sensor, before and after. Bottom: what each failure does to the 14 sensors, with the engines of three more subsets.</em></p>

- **It does not depend on the flight any more.** In new engines, the conditions explain at most 7 % of what is left in the first 15 flights, and most often nothing. This holds for the 16 test engines of the four single failures and for 13 engines of subsets that it never saw.
- **Chosen on the training engines only.** The degree of the polynomial (4) comes from cross-validation by engine with the one-standard-error rule. The first 15 flights of each engine count as healthy; the health and wear labels of the simulator are not used.
- **It works minute by minute.** Subtracting first and averaging over the flight afterwards matters, because a sensor does not follow the conditions in a straight line. Learning from flight averages instead leaves a spread between healthy flights 1.3 (T50) to 38 times (P50) larger.
- **Each failure leaves its own mark**, but not always a single one. The fan lowers P15 and P21 in every engine; the other sensors go up or down depending on whether it loses more efficiency or more flow. The two turbines look alike, which will make them the hardest to tell apart.

Two limits. The simulator has very little sensor noise, so the changes, of up to 100 healthy standard deviations, are much clearer than in a real engine. And the model refuses conditions that are more than 10 % outside the range it learnt from, because a polynomial cannot be trusted there.

`python scripts/evaluate_healthy_state.py` reproduces the tables (`reference_results/healthy_state_*.csv`) and the figure.

## Outputs

`results/report.html` is a self-contained report with the methodology, all tables and the 27 figures of each subset plus 4 global figures, each with an explanation. Each `results/FD00X/` folder contains:

- the preprocessing and calibration statistics;
- the model-selection grid and the chosen model;
- the equation checks and the algorithm comparison;
- metrics per seed and test predictions;
- statistical tests and permutation importance;
- alarms, sensitivity and a physics summary;
- the GB-RBM parameters.

## Thesis

- [English version (PDF)](thesis/GBRBM_thesis_EN.pdf)
- [Original Spanish version (PDF)](thesis/GBRBM_thesis_ES.pdf)
- [LaTeX source](thesis/latex/). Compile it with `lualatex main.tex`, run three times. `generate_bibliography.py` regenerates the bibliography files from `references.bib`.

*Health Diagnosis and Physical Instability in Turbofan Engines using Models Based on Gaussian-Bernoulli Restricted Boltzmann Machines (GB-RBM).* Master's thesis, Daniel Martínez Aguilera, 2026. Supervisor: Juan Manuel Moreno Lamparero.

## Citation

```bibtex
@mastersthesis{martinez2026gbrbm,
  author = {Mart{\'\i}nez Aguilera, Daniel},
  title  = {Health Diagnosis and Physical Instability in Turbofan Engines using Models Based on
            Gaussian-Bernoulli Restricted Boltzmann Machines (GB-RBM)},
  school = {Universidad Cat{\'o}lica de {\'A}vila (UCAV) and IMF Smart Education},
  year   = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The thesis documents in `thesis/` are © 2026 Daniel Martínez Aguilera. The C-MAPSS and N-CMAPSS data belong to NASA and are not included, except three C-MAPSS test engines in `examples/`, used as API examples and in the tests.
