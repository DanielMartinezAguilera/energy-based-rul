"""The saved model refuses corrupted or inconsistent files."""

import shutil

import pytest
from conftest import MODEL_DIR

from rul_core.model import FILES, Model, ModelError


@pytest.fixture
def copy(tmp_path):
    dest = tmp_path / "model"
    shutil.copytree(MODEL_DIR, dest)
    return dest


def test_metadata_is_complete(model):
    m = model.metadata
    for key in ("model_version", "dataset", "features", "gbrbm", "regressor", "test_metrics", "versions"):
        assert key in m
    assert model.healthy.sensors == model.spec.sensors
    assert set(m["sha256"]) == set(FILES)


# system.json holds the settings of the features: changing them would change the predictions.
@pytest.mark.parametrize("file", FILES)
def test_corrupted_file_is_refused(copy, file):
    p = copy / file
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ModelError, match="Checksum"):
        Model.load(copy)


def test_incomplete_model_is_refused(copy, tmp_path):
    with pytest.raises(ModelError, match="No model found"):
        Model.load(tmp_path)
    (copy / "gbrbm.npz").unlink()
    with pytest.raises(ModelError, match="Missing model file"):
        Model.load(copy)
