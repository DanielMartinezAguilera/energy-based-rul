"""Versioned model: everything needed to predict, frozen on disk.

  system.json       names of conditions and sensors, and settings of the features (SystemSpec)
  calibration.npz   healthy-state calibration (means or polynomial, stds, whitening matrices)
  gbrbm.npz         GB-RBM parameters W, a, b
  regressor.joblib  gradient-boosting regressor (scikit-learn)
  intervals.json    limits of the RUL prediction intervals, by band of predicted RUL
  metadata.json     hyperparameters, metrics, library versions and SHA-256 checksums

Loading checks the checksums (a corrupted or swapped file is refused) and warns when the
installed scikit-learn differs from the one that trained the regressor.
"""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import sklearn

from energy_rul.gbrbm import GBRBM

from .healthy import ContinuousCalibration, RegimeCalibration, load_healthy
from .intervals import IntervalCalibration
from .spec import SystemSpec

log = logging.getLogger(__name__)

FILES = ("system.json", "calibration.npz", "gbrbm.npz", "regressor.joblib", "intervals.json")


class ModelError(RuntimeError):
    """The saved model is missing, corrupted or inconsistent."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rbm(path: Path) -> GBRBM:
    """Same as energy_rul.pipeline.load_model (not imported, to keep plotting out of the API)."""
    P = np.load(path)
    mod = GBRBM(P["W"].shape[0], P["W"].shape[1])
    mod.W, mod.a, mod.b = P["W"], P["a"], P["b"]
    return mod


def write_metadata(folder: Path, metadata: dict) -> dict:
    """Save metadata.json with the checksums of the files that are now in ``folder``."""
    metadata = metadata | {"sha256": {f: sha256(folder / f) for f in FILES}}
    text = json.dumps(metadata, indent=2, ensure_ascii=False)
    (folder / "metadata.json").write_text(text + "\n", encoding="utf-8")
    return metadata


@dataclass
class Model:
    spec: SystemSpec
    healthy: RegimeCalibration | ContinuousCalibration
    rbm: GBRBM
    regressor: object
    features: list[str]  # columns of the regressor
    intervals: IntervalCalibration | None = None  # None only while training
    metadata: dict = field(default_factory=dict)

    def save(self, folder: Path, metadata: dict) -> None:
        """``metadata`` must include model_version."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.spec.save(folder / "system.json")
        self.healthy.save(folder / "calibration.npz")
        np.savez(folder / "gbrbm.npz", W=self.rbm.W, a=self.rbm.a, b=self.rbm.b, sensors=np.array(self.healthy.sensors))
        joblib.dump(self.regressor, folder / "regressor.joblib", compress=3)
        self.intervals.save(folder / "intervals.json")
        base = {"features": self.features, "versions": {"scikit-learn": sklearn.__version__}}
        self.metadata = write_metadata(folder, base | metadata)

    @classmethod
    def load(cls, folder: Path) -> Model:
        folder = Path(folder)
        if not (folder / "metadata.json").exists():
            raise ModelError(f"No model found in {folder}. Run `python scripts/export_model.py` first.")
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        for f in FILES:
            if not (folder / f).exists():
                raise ModelError(f"Missing model file: {folder / f}")
            if sha256(folder / f) != metadata["sha256"].get(f):
                raise ModelError(f"Checksum mismatch for {f}: the file does not belong to this model version")
        trained_with = metadata["versions"]["scikit-learn"]
        if trained_with != sklearn.__version__:
            warnings.warn(
                f"Regressor trained with scikit-learn {trained_with}, running {sklearn.__version__}", stacklevel=2
            )
        spec = SystemSpec.load(folder / "system.json")
        healthy = load_healthy(folder / "calibration.npz", spec)
        if healthy.sensors != spec.sensors:
            raise ModelError("system.json and calibration.npz do not have the same sensors")
        model = cls(
            spec,
            healthy,
            load_rbm(folder / "gbrbm.npz"),
            joblib.load(folder / "regressor.joblib"),
            metadata["features"],
            IntervalCalibration.load(folder / "intervals.json"),
            metadata,
        )
        log.info("Loaded model %s (%s)", metadata["model_version"], spec.name)
        return model
