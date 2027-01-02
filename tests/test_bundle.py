"""The model bundle refuses corrupted or inconsistent files."""

import json
import shutil

import pytest
from conftest import MODEL_DIR

from rul_service.bundle import BundleError, ModelBundle


@pytest.fixture
def copy(tmp_path):
    dest = tmp_path / "model"
    shutil.copytree(MODEL_DIR, dest)
    return dest


def test_metadata_is_complete(bundle):
    m = bundle.metadata
    for key in ("model_version", "dataset", "sensors", "gbrbm", "regressor", "settings", "test_metrics", "versions"):
        assert key in m
    assert m["self_checks"]["max_abs_error_served_rul"] == 0


@pytest.mark.parametrize("file", ["gbrbm.npz", "intervals.json"])
def test_corrupted_file_is_refused(copy, file):
    p = copy / file
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(BundleError, match="Checksum"):
        ModelBundle.load(copy)


def test_missing_model_is_refused(tmp_path):
    with pytest.raises(BundleError, match="No model found"):
        ModelBundle.load(tmp_path)


def test_settings_must_match_the_code(copy):
    meta = json.loads((copy / "metadata.json").read_text())
    meta["settings"]["SPAN_EWMA"] = 99
    (copy / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(BundleError, match="SPAN_EWMA"):
        ModelBundle.load(copy)
