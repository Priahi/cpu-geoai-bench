"""Load satellite chips from `.npy`, `.npz`, or GeoTIFF files.

Arrays are returned as float32 NCHW. Values are cast, not rescaled. A caller
that wants reflectance in `[0, 1]` passes a scale such as 255 or 10000.

`.npy` files are loaded with ``allow_pickle=False``.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cpu_geoai_bench.errors import BenchError

_ARRAY_SUFFIXES = {".npy", ".npz"}
_TIFF_SUFFIXES = {".tif", ".tiff"}
_CHIP_KEYS = ("chips", "images", "image", "x", "data", "arr_0")
_LABEL_KEYS = {"labels", "y"}
_LAYOUTS = {"auto", "chw", "hwc", "nchw", "nhwc"}


@dataclass(frozen=True)
class ChipBatch:
    """One float32 NCHW batch and optional integer labels."""

    tiles: np.ndarray
    labels: np.ndarray | None
    source: str
    paths: tuple[str, ...]


def load_chips(path: str | Path, *, layout: str = "auto") -> ChipBatch:
    """Load chips from a file or a directory of chip files.

    A directory is stacked in filename order. ``labels.npy`` in that directory
    is labels, not another chip. A single ``.npz`` may store labels under
    ``labels`` or ``y``. GeoTIFF bands are read as CHW.
    """
    if layout not in _LAYOUTS:
        known = ", ".join(sorted(_LAYOUTS))
        raise BenchError(f"unknown layout {layout!r}; expected one of: {known}")
    chip_path = Path(path)
    if not chip_path.exists():
        raise BenchError(f"chips path not found: {chip_path}")
    if chip_path.is_dir():
        return _load_directory(chip_path, layout)
    if chip_path.is_file():
        return _load_file(chip_path, layout)
    raise BenchError(f"chips path is not a file or directory: {chip_path}")


def _load_directory(path: Path, layout: str) -> ChipBatch:
    files = [
        item
        for item in path.iterdir()
        if item.is_file() and not item.name.startswith(".") and item.name.lower() != "labels.npy"
    ]
    chip_files = [item for item in files if item.suffix.lower() in _ARRAY_SUFFIXES | _TIFF_SUFFIXES]
    if not chip_files:
        raise BenchError(f"no .npy, .npz, or GeoTIFF chips in {path}")
    chip_files.sort(key=lambda item: item.name.casefold())
    source = _one_source(chip_files)
    tiles_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    saw_labels = False
    missed_labels = False
    for item in chip_files:
        array, labels = _read_chip(item, source, layout)
        batch = _to_nchw(array, layout, geotiff=source == "geotiff")
        tiles_parts.append(batch)
        if labels is None:
            missed_labels = True
        else:
            saw_labels = True
            label_parts.append(_as_labels(labels, int(batch.shape[0]), item.name))
    if saw_labels and missed_labels:
        raise BenchError("every npz must include labels, or remove them and use labels.npy")
    tiles = _stack(tiles_parts)
    labels = _directory_labels(path, tiles.shape[0], label_parts if saw_labels else None)
    return ChipBatch(tiles, labels, source, tuple(str(item) for item in chip_files))


def _load_file(path: Path, layout: str) -> ChipBatch:
    source = _source_for(path)
    array, labels = _read_chip(path, source, layout)
    tiles = _to_nchw(array, layout, geotiff=source == "geotiff")
    parsed: np.ndarray | None = None
    if labels is not None:
        parsed = _as_labels(labels, int(tiles.shape[0]), path.name)
    sidecar = path.parent / "labels.npy"
    if parsed is not None and sidecar.is_file():
        raise BenchError("pass labels either inside the npz or as labels.npy, not both")
    if parsed is None and sidecar.is_file():
        parsed = _as_labels(np.load(sidecar, allow_pickle=False), int(tiles.shape[0]), sidecar.name)
    return ChipBatch(tiles, parsed, source, (str(path),))


def _directory_labels(
    path: Path,
    count: int,
    embedded: list[np.ndarray] | None,
) -> np.ndarray | None:
    sidecar = path / "labels.npy"
    if embedded is not None:
        if sidecar.is_file():
            raise BenchError("pass labels either inside the npz files or as labels.npy, not both")
        labels = np.concatenate(embedded, axis=0)
        return _as_labels(labels, count, "labels")
    if not sidecar.is_file():
        return None
    return _as_labels(np.load(sidecar, allow_pickle=False), count, sidecar.name)


def _one_source(files: list[Path]) -> str:
    sources = {_source_for(item) for item in files}
    if len(sources) != 1:
        raise BenchError("a chip directory must contain one file type, not a mix")
    return sources.pop()


def _source_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return "npy"
    if suffix == ".npz":
        return "npz"
    if suffix in _TIFF_SUFFIXES:
        return "geotiff"
    raise BenchError(
        f"unsupported chip file {path.name}; expected .npy, .npz, .tif, or .tiff"
    )


def _read_chip(path: Path, source: str, layout: str) -> tuple[np.ndarray, np.ndarray | None]:
    if source == "geotiff":
        if layout in {"hwc", "nhwc"}:
            raise BenchError("GeoTIFF chips are band-first CHW; use --layout auto, chw, or nchw")
        return _read_geotiff(path), None
    if source == "npy":
        return _numeric(np.load(path, allow_pickle=False), path.name), None
    return _read_npz(path)


def _read_npz(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    with np.load(path, allow_pickle=False) as data:
        files = [str(name) for name in data.files]
        labels = None
        if "labels" in files:
            labels = _numeric(np.asarray(data["labels"]), f"{path.name}:labels")
        elif "y" in files:
            labels = _numeric(np.asarray(data["y"]), f"{path.name}:y")
        array = _npz_chips(data, files, path.name)
    return array, labels


def _npz_chips(data: Any, files: list[str], name: str) -> np.ndarray:
    for key in _CHIP_KEYS:
        if key in files:
            return _numeric(np.asarray(data[key]), f"{name}:{key}")
    keys = [key for key in files if key not in _LABEL_KEYS]
    if len(keys) == 1:
        return _numeric(np.asarray(data[keys[0]]), f"{name}:{keys[0]}")
    raise BenchError(
        f"{name} needs one array, or an array named chips, images, image, x, or data"
    )


def _read_geotiff(path: Path) -> np.ndarray:
    """Read one GeoTIFF as CHW.

    Rasterio is imported here because it is an optional extra. Importing it
    at module import would make GeoTIFF support mandatory.
    """
    try:
        rasterio = importlib.import_module("rasterio")
    except ImportError as exc:
        raise BenchError(
            "GeoTIFF chips need the raster extra: pip install 'cpu-geoai-bench[raster]'"
        ) from exc
    with rasterio.open(path) as src:
        array = np.asarray(src.read())
    return _numeric(array, path.name)


def _numeric(array: np.ndarray, name: str) -> np.ndarray:
    if array.dtype == np.bool_:
        raise BenchError(f"{name} must be numeric, not boolean")
    if not np.issubdtype(array.dtype, np.number):
        raise BenchError(f"{name} must be numeric, got {array.dtype}")
    return array


def _stack(parts: list[np.ndarray]) -> np.ndarray:
    shapes = {tuple(part.shape[1:]) for part in parts}
    if len(shapes) != 1:
        rendered = ", ".join(str(shape) for shape in sorted(shapes))
        raise BenchError(f"chips differ in shape: {rendered}")
    stacked = np.concatenate(parts, axis=0)
    return _finite_nchw(stacked)


def _to_nchw(array: np.ndarray, layout: str, *, geotiff: bool) -> np.ndarray:
    if geotiff and array.ndim == 3:
        return _finite_nchw(array[None, ...])
    if array.ndim == 2:
        batch = array.reshape(1, 1, array.shape[0], array.shape[1])
        return _finite_nchw(batch)
    if array.ndim == 3:
        channels_first = _channels_first_3d(array.shape, layout)
        chip = array if channels_first else np.transpose(array, (2, 0, 1))
        return _finite_nchw(chip[None, ...])
    if array.ndim == 4:
        channels_first = _channels_first_4d(array.shape, layout)
        batch = array if channels_first else np.transpose(array, (0, 3, 1, 2))
        return _finite_nchw(batch)
    raise BenchError(f"chip array rank {array.ndim} is not 2, 3, or 4")


def _channels_first_3d(shape: tuple[int, ...], layout: str) -> bool:
    if layout in {"chw", "nchw"}:
        return True
    if layout in {"hwc", "nhwc"}:
        return False
    sizes = [int(dim) for dim in shape]
    smallest = min(sizes)
    axes = [index for index, size in enumerate(sizes) if size == smallest]
    if len(axes) != 1 or axes[0] not in {0, 2}:
        raise BenchError(
            f"cannot tell CHW from HWC for shape {tuple(sizes)}; pass --layout chw or hwc"
        )
    return axes[0] == 0


def _channels_first_4d(shape: tuple[int, ...], layout: str) -> bool:
    if layout in {"chw", "nchw"}:
        return True
    if layout in {"hwc", "nhwc"}:
        return False
    left, middle, right = (int(dim) for dim in shape[1:])
    as_nchw = left < middle and left < right
    as_nhwc = right < left and right < middle
    if as_nchw and not as_nhwc:
        return True
    if as_nhwc and not as_nchw:
        return False
    raise BenchError(
        f"cannot tell NCHW from NHWC for shape {tuple(int(dim) for dim in shape)}; "
        "pass --layout nchw or nhwc"
    )


def _finite_nchw(batch: np.ndarray) -> np.ndarray:
    tiles = np.ascontiguousarray(batch, dtype=np.float32)
    if tiles.ndim != 4:
        raise BenchError(f"internal chip rank {tiles.ndim}, expected NCHW")
    if tiles.shape[0] < 1 or min(int(dim) for dim in tiles.shape[1:]) < 1:
        raise BenchError("chip dimensions must be positive")
    if not np.isfinite(tiles).all():
        raise BenchError("chips must be finite")
    return tiles


def _as_labels(value: np.ndarray, count: int, name: str) -> np.ndarray:
    labels = np.asarray(value)
    if labels.ndim not in {1, 3}:
        raise BenchError(f"{name} labels must have shape (N,) or (N, H, W)")
    if int(labels.shape[0]) != count:
        raise BenchError(f"{name} labels length {labels.shape[0]} != chip count {count}")
    if not np.isfinite(labels).all():
        raise BenchError(f"{name} labels must be finite")
    if np.issubdtype(labels.dtype, np.floating):
        rounded = np.rint(labels)
        if not np.all(rounded == labels):
            raise BenchError(f"{name} labels must be integers")
        labels = rounded
    return np.ascontiguousarray(labels, dtype=np.int64)
