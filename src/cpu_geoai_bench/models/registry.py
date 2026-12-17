"""Model names the CLI and runner can build."""

from __future__ import annotations

from typing import Literal

from cpu_geoai_bench.errors import BenchError, assert_never
from cpu_geoai_bench.export.recipe import Precision, parse_precision
from cpu_geoai_bench.models.base import InferenceModel
from cpu_geoai_bench.models.mobilenet_tiny import MobileNetTiny
from cpu_geoai_bench.models.numpy_baseline import NumpyBaseline
from cpu_geoai_bench.models.onnx_adapter import OnnxBaseline, OnnxFileModel
from cpu_geoai_bench.models.unet_small import UnetSmall
from cpu_geoai_bench.tasks import TaskSpec

ModelName = Literal[
    "numpy-baseline",
    "unet-small",
    "mobilenet-tiny",
    "onnx-baseline",
    "onnx-file",
]

MODEL_NAMES: tuple[ModelName, ...] = (
    "numpy-baseline",
    "unet-small",
    "mobilenet-tiny",
    "onnx-baseline",
    "onnx-file",
)


def parse_model_name(name: str) -> ModelName:
    """Return a known model name or raise ``BenchError``."""
    match name:
        case "numpy-baseline":
            return "numpy-baseline"
        case "unet-small":
            return "unet-small"
        case "mobilenet-tiny":
            return "mobilenet-tiny"
        case "onnx-baseline":
            return "onnx-baseline"
        case "onnx-file":
            return "onnx-file"
        case _:
            known = ", ".join(MODEL_NAMES)
            raise BenchError(f"unknown model {name!r}; expected one of: {known}")


def build_model(
    name: str,
    task: TaskSpec,
    precision: str,
    *,
    prune_sparsity: float,
    threads: int,
    onnx_path: str | None,
) -> InferenceModel:
    """Construct a model. ``onnx_path`` is required for ``onnx-file`` only."""
    model_name = parse_model_name(name)
    parsed: Precision = parse_precision(precision)
    if threads < 1:
        raise BenchError("threads must be >= 1")
    if not 0.0 <= prune_sparsity < 1.0:
        raise BenchError("prune sparsity must be in [0, 1)")
    if model_name != "onnx-file" and onnx_path is not None:
        raise BenchError("--onnx is only valid with --model onnx-file")
    match model_name:
        case "numpy-baseline":
            return NumpyBaseline(task, parsed, prune_sparsity)
        case "unet-small":
            return UnetSmall(task, parsed, prune_sparsity)
        case "mobilenet-tiny":
            return MobileNetTiny(task, parsed, prune_sparsity)
        case "onnx-baseline":
            return OnnxBaseline(task, parsed, prune_sparsity, threads)
        case "onnx-file":
            if onnx_path is None:
                raise BenchError("onnx-file requires an ONNX path")
            return OnnxFileModel(task, parsed, onnx_path, threads)
        case _ as unreachable:
            assert_never(unreachable)
