"""Public-shaped Earth observation tasks run on synthetic tiles.

``eurosat-rgb`` and ``eurosat-ms`` copy the public EuroSAT layout (64×64,
10 classes, 10 m pixels). They do not ship EuroSAT imagery. ``sen2-seg`` is
a small synthetic land-cover segmentation stand-in at the same ground sample
distance. ``smoke-*`` tasks exist so tests and CI stay short.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.metrics import tile_area_km2

Kind = Literal["classification", "segmentation"]

EUROSAT_CLASSES: tuple[str, ...] = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)

LANDCOVER_CLASSES: tuple[str, ...] = (
    "water",
    "forest",
    "urban",
    "cropland",
    "bare",
    "other",
)


@dataclass(frozen=True)
class TaskSpec:
    """Fixed tile geometry for one benchmark task."""

    name: str
    kind: Kind
    height: int
    width: int
    bands: int
    num_classes: int
    gsd_m: float
    class_names: tuple[str, ...]
    description: str

    def __post_init__(self) -> None:
        if self.kind not in ("classification", "segmentation"):
            raise BenchError(f"unknown task kind {self.kind!r}")
        if self.height < 1 or self.width < 1 or self.bands < 1 or self.num_classes < 1:
            raise BenchError("task dimensions must be positive")
        if self.gsd_m <= 0.0:
            raise BenchError("gsd_m must be positive")
        if len(self.class_names) != self.num_classes:
            raise BenchError("class_names length must equal num_classes")

    @property
    def tile_area_km2(self) -> float:
        return tile_area_km2(self.height, self.width, self.gsd_m)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "height": self.height,
            "width": self.width,
            "bands": self.bands,
            "num_classes": self.num_classes,
            "gsd_m": self.gsd_m,
            "tile_area_km2": self.tile_area_km2,
            "class_names": list(self.class_names),
            "description": self.description,
        }


def _names(prefix: str, count: int) -> tuple[str, ...]:
    return tuple(f"{prefix}{index}" for index in range(count))


_TASKS: dict[str, TaskSpec] = {
    spec.name: spec
    for spec in (
        TaskSpec(
            name="smoke-cls",
            kind="classification",
            height=16,
            width=16,
            bands=3,
            num_classes=4,
            gsd_m=10.0,
            class_names=_names("c", 4),
            description="Small classification task for smoke tests.",
        ),
        TaskSpec(
            name="smoke-seg",
            kind="segmentation",
            height=16,
            width=16,
            bands=4,
            num_classes=3,
            gsd_m=10.0,
            class_names=_names("s", 3),
            description="Small segmentation task for smoke tests.",
        ),
        TaskSpec(
            name="eurosat-rgb",
            kind="classification",
            height=64,
            width=64,
            bands=3,
            num_classes=10,
            gsd_m=10.0,
            class_names=EUROSAT_CLASSES,
            description="EuroSAT-shaped RGB classification tile. Synthetic pixels only.",
        ),
        TaskSpec(
            name="eurosat-ms",
            kind="classification",
            height=64,
            width=64,
            bands=13,
            num_classes=10,
            gsd_m=10.0,
            class_names=EUROSAT_CLASSES,
            description="EuroSAT-shaped 13-band classification tile. Synthetic pixels only.",
        ),
        TaskSpec(
            name="sen2-seg",
            kind="segmentation",
            height=64,
            width=64,
            bands=4,
            num_classes=6,
            gsd_m=10.0,
            class_names=LANDCOVER_CLASSES,
            description="Synthetic 4-band land-cover segmentation tile at 10 m.",
        ),
    )
}


def list_tasks() -> tuple[TaskSpec, ...]:
    """Tasks in registry order."""
    return tuple(_TASKS.values())


def get_task(name: str) -> TaskSpec:
    """Return one task or raise ``BenchError``."""
    try:
        return _TASKS[name]
    except KeyError as exc:
        known = ", ".join(_TASKS)
        raise BenchError(f"unknown task {name!r}; expected one of: {known}") from exc
