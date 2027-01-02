"""Features of the regressor, computed with the functions of the thesis (``energy_rul.physics``).

Everything is causal: the features at cycle t only use cycles <= t, apart from the reference
state of the unit (the mean of its first ``reference_cycles`` cycles).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_rul.data import columns_v, columns_z
from energy_rul.gbrbm import GBRBM
from energy_rul.physics import _slope, build_features, columns_for, filtered_state, physical_quantities

from .healthy import ContinuousCalibration, RegimeCalibration
from .spec import SystemSpec

UNIT_IN_THESIS = "engine"  # energy_rul calls the unit like this


def compute_features(
    table: pd.DataFrame,
    spec: SystemSpec,
    healthy: RegimeCalibration | ContinuousCalibration,
    rbm: GBRBM,
    config: str = "hybrid",
) -> tuple[pd.DataFrame, list[str]]:
    """Features of every cycle and the names of the columns that ``config`` uses.

    ``table`` must be sorted by unit and cycle. ``config`` is one of the ablation settings of
    the thesis: "hybrid", "control_harmonic", "sensors_delta"...
    """
    S = healthy.sensors
    regime, z, v = healthy.transform(table)
    table = spec.one_row_per_cycle(table)
    df = table[["unit", "cycle"]].reset_index(drop=True).rename(columns={"unit": UNIT_IN_THESIS})
    df["RUL"] = table["rul"].to_numpy(float) if "rul" in table else np.nan
    df["regime"] = regime
    df = pd.concat([df, pd.DataFrame(z, columns=columns_z(S)), pd.DataFrame(v, columns=columns_v(S))], axis=1)

    phys = physical_quantities(rbm, filtered_state(df, S, spec.span_ewma))
    feat, groups = build_features(df, S, phys, rbm, spec.reference_cycles, spec.span_ewma)
    # build_features takes the window of the slopes from the global settings of the thesis.
    t, unit = feat["cycle"].astype(float), feat[UNIT_IN_THESIS]
    for slope, of in (("HI_slope", "HI"), ("HI_arm_slope", "HI_arm")):
        feat[slope] = _slope(t, feat[of], unit, spec.slope_window)
    return feat.rename(columns={UNIT_IN_THESIS: "unit", "RUL": "rul"}), columns_for(groups, config)
