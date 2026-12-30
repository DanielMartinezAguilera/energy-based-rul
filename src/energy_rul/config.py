"""Configuration, shared constants and small I/O helpers.

Every result depends only on the values in ``CFG``. Trained models are cached under
``results/FD00X/cache`` and keyed by a fingerprint of the configuration entries they
depend on, so changing a setting automatically invalidates the affected cache files.
"""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")                      # as a script: figures are written to disk
import matplotlib.pyplot as plt

try:                                           # Windows console: UTF-8 output
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

BASE = Path(__file__).resolve().parents[2]     # repository root

CFG = {
    # ---------------- data and preprocessing (Sec. 3.3, 4.1, 4.2) ----------------
    "DATA_DIR": BASE / "data" / "CMaps",
    "RESULTS_DIR": BASE / "results",
    "DATASETS": ["FD001", "FD002", "FD003", "FD004"],
    "HEALTHY_CYCLES": 30,          # first cycles of each training engine = calibration state
    "TOL_STD_SENSOR": 0.02,        # minimum within-regime std to keep a sensor
    "EPS_EIGENVALUE": 1e-6,        # relative floor for the eigenvalues in the whitening
    # ---------------- GB-RBM (Sec. 3.2, 4.3) ----------------
    "VAL_FRACTION_RBM": 0.2,       # training engines held out to validate the GB-RBM
    "GRID_M": [2, 4, 8, 12, 16, 20],
    "M_MAX": 20,                   # practical limit of the exact enumeration (2^20 states per evaluation)
    "GRID_L2": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2],   # penalty (lambda/2)||W||^2
    "L2_MIN": 1e-6,                # lower limit when the lambda grid is extended
    "STD_INIT_W": 0.01,
    "LBFGS_MAXITER": 5000,
    "LBFGS_MEMORY": 30,
    "LBFGS_GTOL": 1e-7,
    "LBFGS_FTOL": 1e-13,
    "PATIENCE_LBFGS": 200,         # iterations without improvement of the validation NLL
    "TOL_IMPROVEMENT": 1e-5,       # minimum improvement (nats/sample) that counts as an improvement
    # comparison with Contrastive Divergence (CD-k / PCD-k)
    "CD_VARIANTS": [("CD", 1), ("CD", 10), ("PCD", 1)],
    "LR_CD": 1e-3,                 # Adam
    "BATCH_CD": 128,
    "MAX_EPOCHS_CD": 3000,
    "EVAL_EVERY_CD": 5,            # epochs between evaluations of the exact NLL
    "PATIENCE_CD": 100,            # epochs without improvement before stopping
    # ---------------- HI, features and instability (Sec. 3.2.6, 3.2.7, 4.4, 4.5) ----------------
    "REFERENCE_CYCLES": 10,        # v_0 = mean of the first cycles of each engine (shortest test series: 19)
    "SPAN_EWMA": 10,               # filtered state: causal exponential moving average
    "SLOPE_WINDOW": 20,
    "ALARM_PERSISTENCE": 5,        # consecutive cycles with lambda_min <= 0 to declare loss of convexity
    # ---------------- regression and evaluation (Sec. 4.6, 4.7, 5) ----------------
    "RUL_MAX": 125,
    "GBR_FIXED": dict(max_iter=500, max_leaf_nodes=31, l2_regularization=1.0),
    "GBR_GRID": [dict(learning_rate=lr, min_samples_leaf=msl)
                 for lr in (0.03, 0.1) for msl in (20, 80)],
    "FOLDS_CV": 5,
    "CUTS_PER_ENGINE": 5,          # random cuts per validation engine (they mimic the test set)
    "SEEDS": [0, 1, 2, 3, 4],
    # ---------------- analysis ----------------
    "PERMUTATION_REPEATS": 20,
    "BOOTSTRAP": 5000,
    "SENS_HEALTHY_CYCLES": [15, 20, 30, 40, 50],
    "SENS_REFERENCE_CYCLES": [5, 10, 15],
    "SENS_SPAN": [5, 10, 20],
    # ---------------- output ----------------
    "DPI": 300,
    "USE_CACHE": True,
}

COLS = ["engine", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
ALL_SENSORS = [f"s{i}" for i in range(1, 22)]
CONFIGS = ["hi_isotonic", "sensors", "sensors_delta", "control_harmonic", "rbm", "hybrid"]
CONFIG_NAMES = {"hi_isotonic": "HI only (isotonic)", "sensors": "Sensors",
                "sensors_delta": "Sensors − engine ref.",
                "control_harmonic": "Sensors − ref. + harmonic energy",
                "rbm": "GB-RBM only", "hybrid": "Hybrid (proposed)"}
CONFIG_COLORS = {"hi_isotonic": "#8e7cc3", "sensors": "#e69138", "sensors_delta": "#6aa84f",
                 "control_harmonic": "#76a5af", "rbm": "#cc4125", "hybrid": "#1f4e79"}

# Published results (test RMSE and Score). Protocol: piecewise-linear target capped at 125;
# the details (capping of the true RUL, windows, normalisation) vary between papers.
# Sources checked: Table 3 of J. Northwestern Polytech. Univ. 39(2), 2021, and
# Table III of arXiv:2007.09868.
LITERATURE = {
    "CNN (Babu et al., 2016)": {"RMSE": [18.45, 30.29, 19.82, 29.16], "Score": [1287, 13570, 1596, 7886]},
    "LSTM (Zheng et al., 2017)": {"RMSE": [16.14, 24.49, 16.18, 28.17], "Score": [338, 4450, 852, 5550]},
    "DCNN (Li et al., 2018)": {"RMSE": [12.61, 22.36, 12.64, 23.31], "Score": [273.7, 10412, 284.1, 12466]},
}

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "figure.max_open_warning": 0})
BLUE, RED, GREY, GREEN, ORANGE = "#1f4e79", "#c0392b", "#7f8c8d", "#27ae60", "#e69138"

_STATE = {"log_file": None}


def set_log_file(path):
    """Also append every log message to ``path`` (None: console only)."""
    _STATE["log_file"] = path


def log(msg=""):
    print(msg, flush=True)
    if _STATE["log_file"] is not None:
        with open(_STATE["log_file"], "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")


def _to_json(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_to_json), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprint(*keys, extra=None):
    """Fingerprint of the part of the configuration a saved result depends on:
    if that configuration changes, the cache is no longer valid and is recomputed."""
    d = {k: CFG[k] for k in keys}
    d["extra"] = extra
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=_to_json).encode()).hexdigest()[:12]
