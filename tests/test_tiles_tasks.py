"""Synthetic tiles and the task registry."""

import numpy as np
import pytest

from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.tasks import EUROSAT_CLASSES, get_task, list_tasks
from cpu_geoai_bench.tiles import synthetic_batch, validate_tiles


def test_registry_covers_public_shapes() -> None:
    names = [task.name for task in list_tasks()]
    assert names == ["smoke-cls", "smoke-seg", "eurosat-rgb", "eurosat-ms", "sen2-seg"]
    assert len(EUROSAT_CLASSES) == 10
    assert get_task("eurosat-ms").bands == 13
    assert get_task("sen2-seg").kind == "segmentation"
    with pytest.raises(BenchError):
        get_task("missing")


def test_tiles_are_deterministic_and_bounded() -> None:
    task = get_task("smoke-cls")
    first, first_labels = synthetic_batch(task, 4, 7)
    second, second_labels = synthetic_batch(task, 4, 7)
    other, _other_labels = synthetic_batch(task, 4, 8)
    assert first.shape == (4, 3, 16, 16)
    assert first.dtype == np.float32
    assert first_labels.shape == (4,)
    assert first_labels.dtype == np.int64
    assert np.array_equal(first, second)
    assert np.array_equal(first_labels, second_labels)
    assert not np.array_equal(first, other)
    assert float(first.min()) >= 0.0
    assert float(first.max()) <= 1.0
    assert int(first_labels.min()) >= 0
    assert int(first_labels.max()) < task.num_classes


def test_segmentation_label_shape() -> None:
    task = get_task("smoke-seg")
    tiles, labels = synthetic_batch(task, 2, 1)
    assert tiles.shape == (2, 4, 16, 16)
    assert labels.shape == (2, 16, 16)
    assert int(labels.max()) < task.num_classes


def test_tile_validation() -> None:
    task = get_task("smoke-cls")
    tiles, _labels = synthetic_batch(task, 1, 0)
    assert validate_tiles(tiles, task).shape == tiles.shape
    with pytest.raises(BenchError):
        validate_tiles(tiles[0], task)
    with pytest.raises(BenchError):
        synthetic_batch(task, 0, 0)
    with pytest.raises(BenchError):
        synthetic_batch(task, 1, -1)
