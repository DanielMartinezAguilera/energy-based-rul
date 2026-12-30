"""Command-line entry point: ``python -m energy_rul`` or ``python scripts/reproduce.py``."""
import argparse
import platform
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

from .config import CFG, save_json, set_log_file
from .pipeline import regenerate_figures, run_subset
from .report import global_summary


def quick_mode():
    """Reduced settings for a 1-2 minute end-to-end smoke test (results go to results_quick/)."""
    CFG.update(GRID_M=[4, 8], GRID_L2=[1e-2], M_MAX=12, CD_VARIANTS=[("CD", 1)], MAX_EPOCHS_CD=60, PATIENCE_CD=20,
               PATIENCE_LBFGS=40, LBFGS_MAXITER=300, SEEDS=[0, 1], FOLDS_CV=3, CUTS_PER_ENGINE=2,
               PERMUTATION_REPEATS=2, BOOTSTRAP=300, SENS_HEALTHY_CYCLES=[20, 30], SENS_REFERENCE_CYCLES=[5, 10],
               SENS_SPAN=[5, 10], GBR_GRID=[dict(learning_rate=0.1, min_samples_leaf=40)])
    CFG["GBR_FIXED"] = dict(CFG["GBR_FIXED"], max_iter=80)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Energy-based RUL estimation: GB-RBM on NASA C-MAPSS")
    ap.add_argument("--datasets", nargs="+", help="subsets to process (default: all four)")
    ap.add_argument("--data-dir", type=Path, help="folder with the NASA files (default: data/CMaps)")
    ap.add_argument("--results-dir", type=Path, help="results folder (default: results/)")
    ap.add_argument("--summary-only", action="store_true", help="only rebuild the global summary and the report")
    ap.add_argument("--quick", action="store_true", help="quick test of the whole pipeline (results_quick/)")
    ap.add_argument("--no-cache", action="store_true", help="retrain everything even if saved models exist")
    ap.add_argument("--refigures", action="store_true",
                    help="redraw all figures from the saved results (no retraining)")
    a = ap.parse_args(argv)
    if a.datasets:
        CFG["DATASETS"] = a.datasets
    if a.data_dir:
        CFG["DATA_DIR"] = a.data_dir
    if a.quick:
        quick_mode()
        CFG["RESULTS_DIR"] = CFG["RESULTS_DIR"].parent / "results_quick"
    if a.results_dir:
        CFG["RESULTS_DIR"] = a.results_dir
    if a.no_cache:
        CFG["USE_CACHE"] = False
    CFG["SEEDS"] = [0] + sorted(s for s in set(CFG["SEEDS"]) if s != 0)   # seed 0 produces the figures
    CFG["RESULTS_DIR"].mkdir(parents=True, exist_ok=True)
    set_log_file(CFG["RESULTS_DIR"] / "log.txt")
    if a.refigures:
        for ds in CFG["DATASETS"]:
            if (CFG["RESULTS_DIR"] / ds / "13_gbrbm_parameters.npz").exists():
                regenerate_figures(ds)
    elif not a.summary_only:
        missing = [d for d in CFG["DATASETS"] if not (CFG["DATA_DIR"] / f"train_{d}.txt").exists()]
        if missing:
            sys.exit(f"Could not find {missing} in {CFG['DATA_DIR']}. Run `python scripts/download_data.py` "
                     "or place the NASA CMaps folder there.")
        save_json({"configuration": CFG, "versions": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__}},
            CFG["RESULTS_DIR"] / f"configuration_{'_'.join(CFG['DATASETS'])}.json")
        for ds in CFG["DATASETS"]:
            run_subset(ds)
    set_log_file(CFG["RESULTS_DIR"] / "log.txt")
    global_summary()


if __name__ == "__main__":
    main()
