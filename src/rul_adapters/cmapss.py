"""NASA C-MAPSS turbofan engines (subsets FD001 to FD004), with the settings of the thesis."""

from __future__ import annotations

import pandas as pd

from energy_rul.config import ALL_SENSORS, CFG
from energy_rul.data import read_subset
from rul_core.spec import SystemSpec

SUBSETS = CFG["DATASETS"]


def spec(subset: str) -> SystemSpec:
    return SystemSpec(
        name=f"NASA C-MAPSS {subset}",
        # Altitude (kft), Mach number and throttle angle: these decimals identify the regimes exactly.
        conditions={"op1": 0, "op2": 2, "op3": 0},
        sensors=list(ALL_SENSORS),
        rul_max=CFG["RUL_MAX"],
        healthy_cycles=CFG["HEALTHY_CYCLES"],
        reference_cycles=CFG["REFERENCE_CYCLES"],
        span_ewma=CFG["SPAN_EWMA"],
        slope_window=CFG["SLOPE_WINDOW"],
        alarm_persistence=CFG["ALARM_PERSISTENCE"],
    )


def load(subset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test). Train units run to failure; test units are cut before it."""
    return tuple(d.rename(columns={"engine": "unit", "RUL": "rul"}) for d in read_subset(subset))
