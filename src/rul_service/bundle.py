"""Versioned model bundle: everything needed to predict, frozen on disk.

models/FD001/
  calibration.npz   healthy-state calibration (regimes, means, stds, whitening matrices)
  gbrbm.npz         GB-RBM parameters W, a, b
  regressor.joblib  hybrid gradient-boosting regressor (scikit-learn)
  intervals.json    limits of the RUL prediction intervals, by band of predicted RUL
  metadata.json     settings, hyperparameters, metrics, library versions and SHA-256 checksums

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

from energy_rul.config import CFG
from energy_rul.gbrbm import GBRBM

from .calibration import Calibration
from .intervals import IntervalCalibration

log = logging.getLogger(__name__)

FILES = ("calibration.npz", "gbrbm.npz", "regressor.joblib", "intervals.json")
# Settings of the thesis that the features depend on: they are stored with the model and
# must match the installed energy_rul configuration.
FEATURE_SETTINGS = ("HEALTHY_CYCLES", "REFERENCE_CYCLES", "SPAN_EWMA", "SLOPE_WINDOW", "ALARM_PERSISTENCE", "RUL_MAX")


class BundleError(RuntimeError):
    """The model bundle is missing, corrupted or inconsistent with the code."""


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


@dataclass
class ModelBundle:
    calibration: Calibration
    rbm: GBRBM
    regressor: object
    intervals: IntervalCalibration
    metadata: dict = field(default_factory=dict)

    @property
    def sensors(self) -> list[str]:
        return self.calibration.sensors

    @property
    def settings(self) -> dict:
        return self.metadata["settings"]

    def save(self, folder: Path, metadata: dict) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.calibration.save(folder / "calibration.npz")
        self.rbm_save(folder / "gbrbm.npz")
        joblib.dump(self.regressor, folder / "regressor.joblib", compress=3)
        self.intervals.save(folder / "intervals.json")
        metadata = dict(metadata)
        metadata["sha256"] = {f: sha256(folder / f) for f in FILES}
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        self.metadata = metadata

    def rbm_save(self, path: Path) -> None:
        np.savez(path, W=self.rbm.W, a=self.rbm.a, b=self.rbm.b, sensors=np.array(self.sensors))

    @classmethod
    def load(cls, folder: Path) -> ModelBundle:
        folder = Path(folder)
        meta_path = folder / "metadata.json"
        if not meta_path.exists():
            raise BundleError(f"No model found in {folder}. Run `python scripts/export_model.py` first.")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        for f in FILES:
            if not (folder / f).exists():
                raise BundleError(f"Missing model file: {folder / f}")
            if sha256(folder / f) != metadata["sha256"][f]:
                raise BundleError(f"Checksum mismatch for {f}: the file does not belong to this model version")
        for k in FEATURE_SETTINGS:
            if metadata["settings"][k] != CFG[k]:
                raise BundleError(
                    f"Setting {k} = {metadata['settings'][k]} in the model, but {CFG[k]} in energy_rul.config"
                )
        trained_with = metadata["versions"]["scikit-learn"]
        if trained_with != sklearn.__version__:
            warnings.warn(
                f"Regressor trained with scikit-learn {trained_with}, running {sklearn.__version__}", stacklevel=2
            )
        bundle = cls(
            Calibration.load(folder / "calibration.npz"),
            load_rbm(folder / "gbrbm.npz"),
            joblib.load(folder / "regressor.joblib"),
            IntervalCalibration.load(folder / "intervals.json"),
            metadata,
        )
        log.info("Loaded model %s (%s, M=%s)", metadata["model_version"], metadata["dataset"], metadata["gbrbm"]["M"])
        return bundle
