"""Pipeline settings that depend on the dataset rather than on the method."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DecadeMovementRule:
    """A mixed code that packs a decade (interval) and a movement flag (binary).

    ``codes`` maps each raw code to ``(decade, movement)``.
    """

    column: str
    codes: Mapping[int, tuple[int, int]]
    outputs: tuple[str, str] = ("decade", "movement")


@dataclass(frozen=True)
class WealthLifeStageRule:
    """A two-digit code: the tens digit is a wealth band, the ones digit a life stage."""

    column: str
    outputs: tuple[str, str] = ("wealth", "life_stage")


@dataclass(frozen=True)
class PipelineConfig:
    drop_features: tuple[str, ...]
    decade_movement: DecadeMovementRule
    wealth_life_stage: WealthLifeStageRule
    fence_multiplier: float = 1.5
    n_components: int | float = 40
    n_clusters: int = 4
    elbow_max_k: int = 10
    random_state: int = 42

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PipelineConfig:
        unknown = sorted(set(data) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise ValueError(f"unknown pipeline settings: {unknown}")
        dm = data["decade_movement"]
        wl = data["wealth_life_stage"]
        return cls(
            drop_features=tuple(data.get("drop_features", ())),
            decade_movement=DecadeMovementRule(
                column=dm["column"],
                codes={int(k): (int(v[0]), int(v[1])) for k, v in dm["codes"].items()},
                outputs=tuple(dm.get("outputs", ("decade", "movement"))),
            ),
            wealth_life_stage=WealthLifeStageRule(
                column=wl["column"],
                outputs=tuple(wl.get("outputs", ("wealth", "life_stage"))),
            ),
            fence_multiplier=float(data.get("fence_multiplier", 1.5)),
            n_components=data.get("n_components", 40),
            n_clusters=int(data.get("n_clusters", 4)),
            elbow_max_k=int(data.get("elbow_max_k", 10)),
            random_state=int(data.get("random_state", 42)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> PipelineConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def default(cls) -> PipelineConfig:
        """Settings for the bundled synthetic dataset."""
        source = resources.files("segmentation").joinpath("config/pipeline.json")
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))

    def replace(self, **changes: Any) -> PipelineConfig:
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "drop_features": list(self.drop_features),
            "decade_movement": {
                "column": self.decade_movement.column,
                "outputs": list(self.decade_movement.outputs),
                "codes": {str(k): list(v) for k, v in self.decade_movement.codes.items()},
            },
            "wealth_life_stage": {
                "column": self.wealth_life_stage.column,
                "outputs": list(self.wealth_life_stage.outputs),
            },
            "fence_multiplier": self.fence_multiplier,
            "n_components": self.n_components,
            "n_clusters": self.n_clusters,
            "elbow_max_k": self.elbow_max_k,
            "random_state": self.random_state,
        }
