"""Names for the export recipes recorded next to each run."""

from __future__ import annotations

from typing import Literal

from cpu_geoai_bench.errors import BenchError, assert_never

Precision = Literal["fp32", "int8"]

RECIPE_FP32 = "fp32-reference"
RECIPE_INT8 = "symmetric-per-tensor-int8-qdq"
RECIPE_EXTERNAL = "external-onnx-graph"


def parse_precision(value: str) -> Precision:
    """Accept ``fp32`` or ``int8``."""
    match value:
        case "fp32":
            return "fp32"
        case "int8":
            return "int8"
        case _:
            raise BenchError(f"unknown precision {value!r}; expected fp32 or int8")


def recipe_for(precision: Precision) -> str:
    """Recipe name stored in the result JSON."""
    match precision:
        case "fp32":
            return RECIPE_FP32
        case "int8":
            return RECIPE_INT8
        case _ as unreachable:
            assert_never(unreachable)
