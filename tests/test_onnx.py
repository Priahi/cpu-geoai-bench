"""ONNX baseline export agrees with the NumPy baseline."""

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto

from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.models.numpy_baseline import NumpyBaseline
from cpu_geoai_bench.models.onnx_adapter import (
    OnnxBaseline,
    OnnxFileModel,
    export_baseline_onnx,
    make_session,
    nchw_to_model_input,
    resolve_model_layout,
)
from cpu_geoai_bench.tasks import get_task
from cpu_geoai_bench.tiles import synthetic_batch


@pytest.mark.parametrize(("task_name", "precision"), [("smoke-cls", "fp32"), ("smoke-cls", "int8"), ("smoke-seg", "fp32"), ("smoke-seg", "int8")])
def test_onnx_baseline_matches_numpy(task_name: str, precision: str) -> None:
    task = get_task(task_name)
    tiles, _labels = synthetic_batch(task, 2, 5)
    numpy_model = NumpyBaseline(task, precision, 0.0)  # type: ignore[arg-type]
    onnx_model = OnnxBaseline(task, precision, 0.0, threads=1)  # type: ignore[arg-type]
    numpy_model.prepare(tiles)
    onnx_model.prepare(tiles)
    assert np.allclose(numpy_model.predict(tiles), onnx_model.predict(tiles), rtol=1e-4, atol=1e-4)


def test_int8_export_stores_an_int8_weight() -> None:
    task = get_task("smoke-cls")
    tiles, _labels = synthetic_batch(task, 1, 0)
    model = NumpyBaseline(task, "int8", 0.0)
    model.prepare(tiles)
    assert model.input_scale is not None
    assert model.weight_scale is not None
    raw = export_baseline_onnx(
        model.weight,
        model.bias,
        kind=task.kind,
        precision="int8",
        input_scale=model.input_scale,
        weight_scale=model.weight_scale,
    )
    proto = onnx.ModelProto()
    proto.ParseFromString(raw)
    dtypes = {item.name: item.data_type for item in proto.graph.initializer}
    assert dtypes["w_q"] == TensorProto.INT8
    assert any(node.op_type == "DequantizeLinear" for node in proto.graph.node)


def test_session_sets_intra_op_threads() -> None:
    task = get_task("smoke-cls")
    tiles, _labels = synthetic_batch(task, 1, 0)
    model = NumpyBaseline(task, "fp32", 0.0)
    model.prepare(tiles)
    payload = export_baseline_onnx(
        model.weight,
        model.bias,
        kind=task.kind,
        precision="fp32",
        input_scale=None,
        weight_scale=None,
    )
    session = make_session(payload, 3)
    options = session.get_session_options()
    assert options.intra_op_num_threads == 3
    assert options.inter_op_num_threads == 1


def test_model_layout_follows_the_static_channel_axis() -> None:
    assert resolve_model_layout(("N", 3, 16, 16), "auto") == "nchw"
    assert resolve_model_layout(("N", 16, 16, 3), "auto") == "nhwc"
    tiles = np.zeros((2, 3, 4, 5), dtype=np.float32)
    feed = nchw_to_model_input(tiles, ("N", 4, 5, 3), layout="auto")
    assert feed.shape == (2, 4, 5, 3)


def test_onnx_file_roundtrip_and_missing_path(tmp_path: Path) -> None:
    task = get_task("smoke-seg")
    tiles, _labels = synthetic_batch(task, 1, 2)
    numpy_model = NumpyBaseline(task, "fp32", 0.0)
    numpy_model.prepare(tiles)
    payload = export_baseline_onnx(
        numpy_model.weight,
        numpy_model.bias,
        kind=task.kind,
        precision="fp32",
        input_scale=None,
        weight_scale=None,
    )
    path = tmp_path / "baseline.onnx"
    path.write_bytes(payload)
    loaded = OnnxFileModel(task, "fp32", str(path), threads=1)
    loaded.prepare(tiles)
    assert np.allclose(loaded.predict(tiles), numpy_model.predict(tiles), rtol=1e-4, atol=1e-4)
    assert loaded.supports_fp32_reference is False
    with pytest.raises(BenchError):
        OnnxFileModel(task, "fp32", str(tmp_path / "missing.onnx"), threads=1)
