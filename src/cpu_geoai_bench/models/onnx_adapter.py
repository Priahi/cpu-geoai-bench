"""ONNX Runtime CPU adapters.

``onnx-baseline`` exports the NumPy baseline (global average pool plus a
linear layer, or a 1×1 convolution) and runs it with
``CPUExecutionProvider``. INT8 stores the weight as an int8 initializer and
dequantizes it; the input is snapped with the same round-half-to-even grid
as ``fake_quant``. ``onnx-file`` runs a caller-supplied graph unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from cpu_geoai_bench import __version__
from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.export.recipe import RECIPE_EXTERNAL, Precision
from cpu_geoai_bench.models.numpy_baseline import NumpyBaseline
from cpu_geoai_bench.quant import QMAX, QMIN, quantize_int8
from cpu_geoai_bench.tasks import Kind, TaskSpec
from cpu_geoai_bench.tiles import validate_tiles


def _scalar(name: str, value: float | int, dtype: np.dtype[Any]) -> onnx.TensorProto:
    return numpy_helper.from_array(np.array(value, dtype=dtype), name=name)


def _input_quant_nodes(scale_name: str) -> list[onnx.NodeProto]:
    """Match ``fake_quant``: clip(rint(x / scale), -128, 127) * scale."""
    return [
        helper.make_node("Div", ["tiles", scale_name], ["q_div"]),
        helper.make_node("Round", ["q_div"], ["q_round"]),
        helper.make_node("Clip", ["q_round", "q_min", "q_max"], ["q_clip"]),
        helper.make_node("Mul", ["q_clip", scale_name], ["q_input"]),
    ]


def export_baseline_onnx(
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    kind: Kind,
    precision: Precision,
    input_scale: float | None,
    weight_scale: float | None,
) -> bytes:
    """Serialize the baseline graph. INT8 weights are stored as int8."""
    bias32 = np.ascontiguousarray(bias, dtype=np.float32)
    if kind == "classification":
        bands = int(weight.shape[0])
        classes = int(weight.shape[1])
        output_shape: list[str | int] = ["N", classes]
    elif kind == "segmentation":
        classes = int(weight.shape[0])
        bands = int(weight.shape[1])
        output_shape = ["N", classes, "H", "W"]
    else:
        raise BenchError(f"unknown task kind {kind!r}")

    initializers: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []
    signal = "tiles"
    if precision == "int8":
        if input_scale is None or weight_scale is None:
            raise BenchError("int8 ONNX export needs input and weight scales")
        if input_scale <= 0.0 or weight_scale <= 0.0:
            raise BenchError("int8 scales must be positive")
        initializers.extend(
            [
                _scalar("in_scale", float(input_scale), np.dtype(np.float32)),
                _scalar("q_min", float(QMIN), np.dtype(np.float32)),
                _scalar("q_max", float(QMAX), np.dtype(np.float32)),
            ]
        )
        nodes.extend(_input_quant_nodes("in_scale"))
        signal = "q_input"
        export_weight = weight
        if kind == "segmentation":
            export_weight = np.reshape(weight, (classes, bands, 1, 1))
        codes = quantize_int8(export_weight, weight_scale)
        initializers.append(numpy_helper.from_array(np.ascontiguousarray(codes), name="w_q"))
        initializers.append(_scalar("w_scale", float(weight_scale), np.dtype(np.float32)))
        initializers.append(_scalar("w_zp", 0, np.dtype(np.int8)))
        nodes.append(helper.make_node("DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["w_f"]))
        weight_name = "w_f"
    elif precision == "fp32":
        export_weight = np.ascontiguousarray(weight, dtype=np.float32)
        if kind == "segmentation":
            export_weight = np.reshape(export_weight, (classes, bands, 1, 1))
        initializers.append(numpy_helper.from_array(export_weight, name="w_f"))
        weight_name = "w_f"
    else:
        raise BenchError(f"unknown precision {precision!r}")

    initializers.append(numpy_helper.from_array(bias32, name="bias"))
    if kind == "classification":
        nodes.append(
            helper.make_node(
                "ReduceMean",
                [signal],
                ["pooled"],
                axes=[2, 3],
                keepdims=0,
            )
        )
        nodes.append(helper.make_node("MatMul", ["pooled", weight_name], ["mm"]))
        nodes.append(helper.make_node("Add", ["mm", "bias"], ["logits"]))
    else:
        nodes.append(
            helper.make_node(
                "Conv",
                [signal, weight_name, "bias"],
                ["logits"],
                kernel_shape=[1, 1],
                pads=[0, 0, 0, 0],
            )
        )

    graph = helper.make_graph(
        nodes,
        "numpy_baseline",
        [helper.make_tensor_value_info("tiles", TensorProto.FLOAT, ["N", bands, "H", "W"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, output_shape)],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    model.producer_name = "cpu-geoai-bench"
    model.producer_version = __version__
    onnx.checker.check_model(model)
    return model.SerializeToString()


def make_session(model_bytes: bytes, threads: int) -> ort.InferenceSession:
    """Load a graph on the CPU execution provider."""
    if threads < 1:
        raise BenchError("threads must be >= 1")
    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise BenchError("ONNX Runtime has no CPUExecutionProvider")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    # Extended fusions rewrite the INT8 round/clip grid. Basic keeps the exported recipe.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.log_severity_level = 3
    return ort.InferenceSession(
        model_bytes,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


ModelLayout = Literal["auto", "nchw", "nhwc"]


def _static_dim(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.isdigit() and int(value) > 0:
        return int(value)
    return None


@dataclass(frozen=True)
class OnnxInput:
    """One float32 input on a CPU ONNX Runtime session."""

    session: ort.InferenceSession
    name: str
    shape: tuple[Any, ...]
    type_name: str


def open_onnx(source: Path | bytes, threads: int) -> OnnxInput:
    """Open an ONNX file, or cached bytes, on ``CPUExecutionProvider``."""
    if isinstance(source, Path):
        if not source.is_file():
            raise BenchError(f"ONNX file not found: {source}")
        payload = source.read_bytes()
    else:
        payload = source
    session = make_session(payload, threads)
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise BenchError(f"ONNX model must have one input, found {len(inputs)}")
    info = inputs[0]
    return OnnxInput(session, str(info.name), tuple(info.shape), str(info.type))


def require_float_input(type_name: str) -> None:
    """Reject graphs whose only input is not float32."""
    if type_name not in {"tensor(float)", "tensor(float32)"}:
        raise BenchError(
            f"ONNX input type {type_name} is not float32. "
            "Cast the graph to float32 before benchmarking."
        )


def resolve_model_layout(shape: tuple[Any, ...], layout: ModelLayout) -> Literal["nchw", "nhwc"]:
    """Decide whether the graph input is NCHW or NHWC."""
    if len(shape) != 4:
        raise BenchError(f"ONNX input must be rank 4 NCHW or NHWC, got {list(shape)}")
    if layout in {"nchw", "nhwc"}:
        return layout
    if layout != "auto":
        raise BenchError("model layout must be auto, nchw, or nhwc")
    left = _static_dim(shape[1])
    right = _static_dim(shape[3])
    if left is not None and (right is None or left < right):
        return "nchw"
    if right is not None and (left is None or right < left):
        return "nhwc"
    if left is not None and right is not None:
        raise BenchError(
            "ONNX input channel axis is ambiguous; pass --model-layout nchw or nhwc"
        )
    return "nchw"


def nchw_to_model_input(
    tiles: np.ndarray,
    shape: tuple[Any, ...],
    *,
    layout: ModelLayout = "auto",
) -> np.ndarray:
    """Transpose an NCHW batch into the graph's input layout and check static dims."""
    if tiles.ndim != 4:
        raise BenchError(f"tiles must be NCHW, got rank {tiles.ndim}")
    resolved = resolve_model_layout(shape, layout)
    if resolved == "nhwc":
        feed = np.transpose(tiles, (0, 2, 3, 1))
    else:
        feed = tiles
    array = np.ascontiguousarray(feed, dtype=np.float32)
    actual = tuple(int(dim) for dim in array.shape)
    for index, dim in enumerate(shape):
        static = _static_dim(dim)
        if static is not None and static != actual[index]:
            raise BenchError(
                f"ONNX input axis {index} is {static} but the batch has {actual[index]} "
                f"(model shape {list(shape)}, batch shape {list(actual)})"
            )
    return array


class OnnxBaseline:
    """ONNX Runtime session for the NumPy baseline's exported graph."""

    supports_fp32_reference = True

    def __init__(
        self,
        task: TaskSpec,
        precision: Precision,
        prune_sparsity: float,
        threads: int,
    ) -> None:
        self.name = "onnx-baseline"
        self.task = task
        self.precision: Precision = precision
        self.prune_sparsity = prune_sparsity
        self.threads = threads
        self._numpy = NumpyBaseline(task, precision, prune_sparsity)
        self._session: ort.InferenceSession | None = None
        self._ready = False

    def prepare(self, tiles: np.ndarray) -> None:
        self._numpy.prepare(tiles)
        payload = export_baseline_onnx(
            self._numpy.weight,
            self._numpy.bias,
            kind=self.task.kind,
            precision=self.precision,
            input_scale=self._numpy.input_scale,
            weight_scale=self._numpy.weight_scale,
        )
        self._session = make_session(payload, self.threads)
        self._ready = True

    def predict(self, tiles: np.ndarray) -> np.ndarray:
        if not self._ready or self._session is None:
            raise BenchError("call prepare() before predict()")
        batch = validate_tiles(tiles, self.task)
        outputs = self._session.run(None, {"tiles": np.ascontiguousarray(batch, dtype=np.float32)})
        return np.ascontiguousarray(outputs[0], dtype=np.float32)

    def export_record(self) -> dict[str, Any]:
        record = self._numpy.export_record()
        record["runtime"] = "onnxruntime"
        return record


class OnnxFileModel:
    """Run an existing ONNX file. The graph's own precision is not rewritten."""

    supports_fp32_reference = False

    def __init__(self, task: TaskSpec, precision: Precision, path: str, threads: int) -> None:
        self.name = "onnx-file"
        self.task = task
        self.precision: Precision = precision
        self.path = Path(path)
        self.threads = threads
        if not self.path.is_file():
            raise BenchError(f"ONNX file not found: {self.path}")
        self._session = make_session(self.path.read_bytes(), threads)
        inputs = self._session.get_inputs()
        if len(inputs) != 1:
            raise BenchError(f"onnx-file expects one input, found {len(inputs)}")
        self._input_name = inputs[0].name
        shape = inputs[0].shape
        if len(shape) != 4:
            raise BenchError(f"ONNX input must be NCHW rank 4, got shape {shape}")
        channels = shape[1]
        if isinstance(channels, int) and channels != task.bands:
            raise BenchError(
                f"ONNX input channels {channels} do not match task bands {task.bands}"
            )
        self._ready = True

    def prepare(self, tiles: np.ndarray) -> None:
        validate_tiles(tiles, self.task)
        self._ready = True

    def predict(self, tiles: np.ndarray) -> np.ndarray:
        if not self._ready:
            raise BenchError("call prepare() before predict()")
        batch = validate_tiles(tiles, self.task)
        outputs = self._session.run(None, {self._input_name: batch})
        return np.ascontiguousarray(outputs[0], dtype=np.float32)

    def export_record(self) -> dict[str, Any]:
        return {
            "recipe": RECIPE_EXTERNAL,
            "precision": self.precision,
            "prune_sparsity": 0.0,
            "bands": self.task.bands,
            "weight_scales": {},
            "activation_scales": {},
            "onnx_path": str(self.path),
        }
