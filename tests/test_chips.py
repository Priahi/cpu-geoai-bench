"""Chip loaders for npy, npz, and GeoTIFF."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from cpu_geoai_bench.chips import load_chips
from cpu_geoai_bench.errors import BenchError


def test_npy_directory_auto_layout_and_labels(tmp_path: Path) -> None:
    for index in range(3):
        chip = np.full((8, 8, 3), index, dtype=np.uint8)
        np.save(tmp_path / f"tile_{index}.npy", chip)
    np.save(tmp_path / "labels.npy", np.array([2, 0, 1], dtype=np.int64))
    loaded = load_chips(tmp_path)
    assert loaded.source == "npy"
    assert loaded.tiles.shape == (3, 3, 8, 8)
    assert loaded.tiles.dtype == np.float32
    assert loaded.tiles[2, 0, 0, 0] == pytest.approx(2.0)
    assert loaded.labels is not None
    assert loaded.labels.tolist() == [2, 0, 1]


def test_chw_npy_and_batch_npz(tmp_path: Path) -> None:
    np.save(tmp_path / "one.npy", np.ones((4, 5, 6), dtype=np.float64))
    loaded = load_chips(tmp_path / "one.npy", layout="chw")
    assert loaded.tiles.shape == (1, 4, 5, 6)

    batch = tmp_path / "batch.npz"
    images = np.zeros((2, 3, 4, 5), dtype=np.float16)
    images[1, 0, 0, 0] = 7
    np.savez(batch, images=images, y=np.array([0, 1]))
    loaded = load_chips(batch)
    assert loaded.source == "npz"
    assert loaded.tiles.shape == (2, 3, 4, 5)
    assert loaded.tiles[1, 0, 0, 0] == pytest.approx(7.0)
    assert loaded.labels is not None
    assert loaded.labels.tolist() == [0, 1]


def test_ambiguous_shape_asks_for_layout(tmp_path: Path) -> None:
    path = tmp_path / "square.npy"
    np.save(path, np.zeros((4, 4, 4), dtype=np.float32))
    with pytest.raises(BenchError, match="--layout"):
        load_chips(path)


def test_geotiff_requires_the_raster_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tif = tmp_path / "chip.tif"
    tif.write_bytes(b"not-a-tiff")

    def missing(name: str) -> object:
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(BenchError, match="raster"):
        load_chips(tif)


def test_geotiff_reads_band_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Source:
        def read(self) -> np.ndarray:
            return np.arange(4 * 5 * 6, dtype=np.uint16).reshape(4, 5, 6)

        def __enter__(self) -> "_Source":
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    class _Rasterio:
        @staticmethod
        def open(_path: Path) -> _Source:
            return _Source()

    monkeypatch.setattr(importlib, "import_module", lambda _name: _Rasterio)
    first = tmp_path / "a.tif"
    second = tmp_path / "b.tif"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    loaded = load_chips(tmp_path)
    assert loaded.source == "geotiff"
    assert loaded.tiles.shape == (2, 4, 5, 6)
    assert loaded.labels is None
