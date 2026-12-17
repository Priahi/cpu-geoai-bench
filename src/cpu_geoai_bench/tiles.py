"""Deterministic synthetic tiles and labels.

The generator is NumPy's PCG64 (``default_rng``). The same ``seed`` yields
the same arrays. A class-dependent spectral offset is added so a linear
readout is not looking at pure noise, then values are clipped to ``[0, 1]``.
"""

from __future__ import annotations

import numpy as np

from cpu_geoai_bench.errors import BenchError, assert_never
from cpu_geoai_bench.tasks import TaskSpec


def validate_tiles(tiles: np.ndarray, task: TaskSpec) -> np.ndarray:
    """Require a finite NCHW batch that matches ``task``."""
    array = np.asarray(tiles)
    if array.ndim != 4:
        raise BenchError(f"tiles must be NCHW, got rank {array.ndim}")
    expected = (task.bands, task.height, task.width)
    if array.shape[0] < 1:
        raise BenchError("batch must contain at least one tile")
    if array.shape[1:] != expected:
        raise BenchError(f"expected tile shape {expected}, got {array.shape[1:]}")
    if not np.isfinite(array).all():
        raise BenchError("tiles must be finite")
    return np.ascontiguousarray(array, dtype=np.float32)


def synthetic_batch(task: TaskSpec, count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(tiles, labels)`` for ``count`` tiles.

    Tiles are ``float32`` NCHW in ``[0, 1]``. Classification labels are
    ``int64`` of shape ``(count,)``. Segmentation labels are ``int64`` of
    shape ``(count, height, width)``.
    """
    if count < 1:
        raise BenchError("tile count must be >= 1")
    if seed < 0:
        raise BenchError("seed must be >= 0")
    rng = np.random.default_rng(seed)
    tiles = rng.random((count, task.bands, task.height, task.width), dtype=np.float32)
    if task.kind == "classification":
        labels = rng.integers(0, task.num_classes, size=count, dtype=np.int64)
        cue = np.zeros_like(tiles)
        cue[np.arange(count), labels % task.bands] = np.float32(0.15)
        tiles = tiles + cue
    elif task.kind == "segmentation":
        labels = rng.integers(
            0,
            task.num_classes,
            size=(count, task.height, task.width),
            dtype=np.int64,
        )
        for class_id in range(task.num_classes):
            band = class_id % task.bands
            mask = labels == class_id
            tiles[:, band] += np.where(mask, np.float32(0.12), np.float32(0.0))
    else:
        assert_never(task.kind)
    np.clip(tiles, 0.0, 1.0, out=tiles)
    return np.ascontiguousarray(tiles, dtype=np.float32), labels
