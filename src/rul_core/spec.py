"""Description of the monitored system: the only thing that changes between datasets."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class SystemSpec:
    name: str
    # operating condition -> decimals that identify its discrete regimes, or None if it is continuous
    conditions: dict[str, int | None]
    sensors: list[str]  # candidates in training; the ones that carry information once trained
    rul_max: float  # the target is min(RUL, rul_max)
    healthy_cycles: int  # first cycles of each training unit = healthy state
    reference_cycles: int  # first cycles of a unit that define its own starting point
    span_ewma: int  # causal smoothing of the state
    slope_window: int
    alarm_persistence: int  # consecutive cycles with lambda_min <= 0 that fire the alarm

    def __post_init__(self):
        if len({d is None for d in self.conditions.values()}) > 1:
            raise ValueError("Discrete and continuous conditions cannot be mixed")

    @property
    def continuous(self) -> bool:
        """The conditions change all the time. Each cycle may then have several readings (rows)."""
        return None in self.conditions.values()

    def one_row_per_cycle(self, table: pd.DataFrame) -> pd.DataFrame:
        """The rows that identify the cycles (unit, cycle, rul). The readings are in ``table``."""
        if not self.continuous:
            return table
        return table.drop_duplicates(["unit", "cycle"]).reset_index(drop=True)

    @property
    def columns(self) -> list[str]:
        """What a history must contain to predict."""
        return ["cycle", *self.conditions, *self.sensors]

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> SystemSpec:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
