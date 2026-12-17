"""Structural baselines: shapes, determinism, and INT8 preparation."""

import numpy as np
import pytest

from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.models.numpy_baseline import NumpyBaseline
from cpu_geoai_bench.models.registry import build_model
from cpu_geoai_bench.models.unet_small import UnetSmall
from cpu_geoai_bench.tasks import TaskSpec, get_task
from cpu_geoai_bench.tiles import synthetic_batch


@pytest.mark.parametrize(
    ("model_name", "task_name", "precision"),
    [
        ("numpy-baseline", "smoke-cls", "fp32"),
        ("numpy-baseline", "smoke-cls", "int8"),
        ("numpy-baseline", "smoke-seg", "fp32"),
        ("numpy-baseline", "smoke-seg", "int8"),
        ("unet-small", "smoke-cls", "fp32"),
        ("unet-small", "smoke-seg", "int8"),
        ("mobilenet-tiny", "smoke-cls", "int8"),
        ("mobilenet-tiny", "smoke-seg", "fp32"),
    ],
)
def test_forward_shape_is_finite_and_repeatable(model_name: str, task_name: str, precision: str) -> None:
    task = get_task(task_name)
    tiles, _labels = synthetic_batch(task, 2, 3)
    model = build_model(model_name, task, precision, prune_sparsity=0.0, threads=1, onnx_path=None)
    model.prepare(tiles)
    first = model.predict(tiles)
    second = model.predict(tiles)
    if task.kind == "classification":
        assert first.shape == (2, task.num_classes)
    else:
        assert first.shape == (2, task.num_classes, task.height, task.width)
    assert np.isfinite(first).all()
    assert np.array_equal(first, second)
    record = model.export_record()
    assert record["bands"] == task.bands
    assert record["precision"] == precision


def test_weights_ignore_precision_and_tile_seed() -> None:
    task = get_task("smoke-cls")
    left = NumpyBaseline(task, "fp32", 0.0)
    right = NumpyBaseline(task, "int8", 0.0)
    assert np.array_equal(left.weight, right.weight)
    tiles, _labels = synthetic_batch(task, 1, 0)
    with pytest.raises(BenchError):
        right.predict(tiles)
    right.prepare(tiles)
    assert right.weight_scale is not None
    assert right.weight_scale > 0.0


def test_unet_rejects_spatial_size_not_divisible_by_four() -> None:
    task = TaskSpec(
        name="odd",
        kind="segmentation",
        height=6,
        width=8,
        bands=3,
        num_classes=2,
        gsd_m=10.0,
        class_names=("a", "b"),
        description="odd",
    )
    with pytest.raises(BenchError):
        UnetSmall(task, "fp32", 0.0)


def test_unknown_model_and_misplaced_onnx_path() -> None:
    task = get_task("smoke-cls")
    with pytest.raises(BenchError):
        build_model("resnet", task, "fp32", prune_sparsity=0.0, threads=1, onnx_path=None)
    with pytest.raises(BenchError):
        build_model("numpy-baseline", task, "fp32", prune_sparsity=0.0, threads=1, onnx_path="x.onnx")
