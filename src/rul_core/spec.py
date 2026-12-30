"""Description of the monitored system: the only thing that changes between datasets."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class SystemSpec:
    name: str
    conditions: dict[str, int]  # operating condition -> decimals that identify its discrete regimes
    sensors: list[str]  # candidates in training; the ones that carry information once trained
    rul_max: float  # the target is min(RUL, rul_max)
    healthy_cycles: int  # first cycles of each training unit = healthy state
    reference_cycles: int  # first cycles of a unit that define its own starting point
    span_ewma: int  # causal smoothing of the state
    slope_window: int
    alarm_persistence: int  # consecutive cycles with lambda_min <= 0 that fire the alarm

    @property
    def columns(self) -> list[str]:
        """What a history must contain to predict."""
        return ["cycle", *self.conditions, *self.sensors]

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> SystemSpec:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
