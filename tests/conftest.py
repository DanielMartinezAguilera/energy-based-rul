import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rul_service.bundle import ModelBundle  # noqa: E402
from rul_service.predictor import Predictor  # noqa: E402

MODEL_DIR = ROOT / "models" / "FD001"
DATA_DIR = ROOT / "data" / "CMaps"
EXAMPLES = ROOT / "examples"

# Tests that need the NASA files (downloaded with scripts/download_data.py) are skipped if absent.
needs_data = pytest.mark.skipif(
    not (DATA_DIR / "test_FD001.txt").exists(), reason="C-MAPSS not downloaded (python scripts/download_data.py)"
)


def load_example(engine: int) -> dict:
    return json.loads((EXAMPLES / f"fd001_test_engine_{engine:03d}.json").read_text(encoding="utf-8"))


def example_history(engine: int) -> pd.DataFrame:
    return pd.DataFrame(load_example(engine)["cycles"])


@pytest.fixture(scope="session")
def bundle():
    return ModelBundle.load(MODEL_DIR)


@pytest.fixture(scope="session")
def predictor(bundle):
    return Predictor(bundle)


@pytest.fixture(scope="session")
def thesis_predictions():
    """RUL predicted by the thesis evaluation for every FD001 test engine (saved at export)."""
    return pd.read_csv(MODEL_DIR / "test_predictions.csv").set_index("engine")
