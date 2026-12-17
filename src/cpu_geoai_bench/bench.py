"""Benchmark an ONNX file on real chips, or a built-in model on synthetic tiles."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cpu_geoai_bench import __version__
from cpu_geoai_bench.chips import load_chips
from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.export.recipe import RECIPE_EXTERNAL
from cpu_geoai_bench.hardware import read_rapl_energy_uj
from cpu_geoai_bench.measure.runner import (
    EnergyReader,
    Timer,
    assemble_result,
    base_notes,
    build_metrics,
    check_run_args,
    energy_fields,
    format_result,
    run_benchmark,
    time_batches,
)
from cpu_geoai_bench.metrics import DEFAULT_USD_PER_CPU_HOUR, tile_area_km2
from cpu_geoai_bench.models.onnx_adapter import (
    ModelLayout,
    nchw_to_model_input,
    open_onnx,
    require_float_input,
)
from cpu_geoai_bench.schema import SCHEMA_VERSION
from cpu_geoai_bench.tasks import TaskSpec, get_task
from cpu_geoai_bench.tiles import synthetic_batch

_ORT_BUILTINS = frozenset({"onnx-baseline", "onnx-file"})


def benchmark(
    *,
    onnx: str | None = None,
    model: str | None = None,
    chips: str | Path | None = None,
    synthetic: bool = False,
    task: str | None = None,
    precision: str | None = None,
    device: str = "cpu",
    repeats: int = 10,
    warmup: int = 2,
    batch_size: int = 1,
    seed: int = 0,
    threads: int | Sequence[int] = 1,
    layout: str = "auto",
    model_layout: str = "auto",
    gsd_m: float | None = None,
    scale: float = 1.0,
    prune_sparsity: float = 0.0,
    usd_per_cpu_hour: float = DEFAULT_USD_PER_CPU_HOUR,
    timer: Timer = time.perf_counter,
    energy_reader: EnergyReader | None = None,
) -> dict[str, Any]:
    """Time one model.

    Pass ``chips`` and ``onnx`` to benchmark a user ONNX file on satellite
    chips. Pass ``synthetic=True`` to time deterministic noise tiles. A
    sequence of ``threads`` values sweeps ONNX Runtime ``intra_op_num_threads``
    and returns a document with ``kind`` ``thread_sweep``.
    """
    check_run_args(
        repeats=repeats,
        warmup=warmup,
        batch_size=batch_size,
        seed=seed,
        usd_per_cpu_hour=usd_per_cpu_hour,
        device=device,
    )
    if chips is not None and synthetic:
        raise BenchError("pass either chips or synthetic=True, not both")
    if chips is None and not synthetic:
        raise BenchError("pass chips or synthetic=True")
    if scale != 1.0 and chips is None:
        raise BenchError("scale applies to chips, not the synthetic microbenchmark")
    if gsd_m is not None and synthetic:
        raise BenchError("synthetic mode takes ground sample distance from the task")
    if layout != "auto" and chips is None:
        raise BenchError("layout applies to chips, not the synthetic microbenchmark")
    if model_layout != "auto" and onnx is None:
        raise BenchError("model_layout applies to an ONNX file")
    if onnx is not None and prune_sparsity != 0.0:
        raise BenchError("prune applies to built-in models, not an ONNX file")
    if not math.isfinite(scale) or scale <= 0.0:
        raise BenchError("scale must be a finite number greater than 0")
    counts = _thread_counts(threads)
    graph_layout = _model_layout(model_layout)
    if chips is not None:
        if onnx is None:
            raise BenchError("chip runs need an ONNX file path")
        if model not in {None, "onnx-file"}:
            raise BenchError("chip runs take an ONNX file; built-in models use synthetic=True")
        return _package(
            _time_onnx_file(
                Path(onnx),
                chips=chips,
                synthetic_task=None,
                counts=counts,
                precision=_precision_label(precision, onnx_file=True),
                repeats=repeats,
                warmup=warmup,
                batch_size=batch_size,
                seed=seed,
                layout=layout,
                model_layout=graph_layout,
                gsd_m=gsd_m,
                scale=scale,
                usd_per_cpu_hour=usd_per_cpu_hour,
                timer=timer,
                energy_reader=energy_reader,
            )
        )
    if onnx is not None and model not in {None, "onnx-file"}:
        raise BenchError("pass either a built-in model or an ONNX file, not both")
    if onnx is not None:
        if task is None:
            raise BenchError("synthetic ONNX runs need a task name for the tile shape")
        return _package(
            _time_onnx_file(
                Path(onnx),
                chips=None,
                synthetic_task=task,
                counts=counts,
                precision=_precision_label(precision, onnx_file=True),
                repeats=repeats,
                warmup=warmup,
                batch_size=batch_size,
                seed=seed,
                layout="auto",
                model_layout=graph_layout,
                gsd_m=None,
                scale=1.0,
                usd_per_cpu_hour=usd_per_cpu_hour,
                timer=timer,
                energy_reader=energy_reader,
            )
        )
    if model is None or task is None:
        raise BenchError("synthetic built-in runs need model and task")
    if len(counts) > 1 and model not in _ORT_BUILTINS:
        raise BenchError(
            "a thread sweep sets ONNX Runtime intra_op_num_threads; "
            "pass one thread count for this model, or benchmark an ONNX file"
        )
    label = _precision_label(precision, onnx_file=False)
    runs = [
        run_benchmark(
            task,
            model,
            label,
            repeats=repeats,
            warmup=warmup,
            batch_size=batch_size,
            seed=seed,
            prune_sparsity=prune_sparsity,
            usd_per_cpu_hour=usd_per_cpu_hour,
            threads=count,
            timer=timer,
            energy_reader=energy_reader,
        )
        for count in counts
    ]
    return _package(runs)


def format_benchmark(result: dict[str, Any]) -> str:
    """Text for one run or a thread sweep."""
    if result.get("kind") == "thread_sweep":
        return _format_sweep(result)
    return format_result(result)


def _package(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if len(runs) == 1:
        return runs[0]
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "cpu-geoai-bench",
        "tool_version": __version__,
        "kind": "thread_sweep",
        "threads": [int(run["threads"]) for run in runs],
        "runs": runs,
    }


def _thread_counts(threads: int | Sequence[int]) -> list[int]:
    if isinstance(threads, bool):
        raise BenchError("threads must be an int or a sequence of ints")
    if isinstance(threads, int):
        values = [threads]
    elif isinstance(threads, (str, bytes)):
        raise BenchError("threads must be an int or a sequence of ints")
    else:
        values = []
        for item in threads:
            if isinstance(item, bool) or not isinstance(item, int):
                raise BenchError("threads must be an int or a sequence of ints")
            values.append(item)
    if not values:
        raise BenchError("threads must contain at least one count")
    if any(count < 1 for count in values):
        raise BenchError("threads must be >= 1")
    if len(set(values)) != len(values):
        raise BenchError("thread counts must be unique")
    return values


def _model_layout(value: str) -> ModelLayout:
    match value:
        case "auto":
            return "auto"
        case "nchw":
            return "nchw"
        case "nhwc":
            return "nhwc"
        case _:
            raise BenchError("model layout must be auto, nchw, or nhwc")


def _precision_label(precision: str | None, *, onnx_file: bool) -> str:
    if precision is None:
        return "external" if onnx_file else "fp32"
    if precision not in {"fp32", "int8"}:
        raise BenchError("precision must be fp32 or int8")
    return precision


def _apply_scale(tiles: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return tiles
    return np.ascontiguousarray(tiles / np.float32(scale), dtype=np.float32)


def _complete_batches(
    tiles: np.ndarray,
    labels: np.ndarray | None,
    batch_size: int,
) -> tuple[list[np.ndarray], list[np.ndarray | None], int]:
    count = int(tiles.shape[0])
    usable = (count // batch_size) * batch_size
    if usable < batch_size:
        raise BenchError(
            f"need at least {batch_size} chips for batch size {batch_size}, loaded {count}"
        )
    starts = range(0, usable, batch_size)
    tile_batches = [np.ascontiguousarray(tiles[start : start + batch_size]) for start in starts]
    if labels is None:
        label_batches: list[np.ndarray | None] = [None for _ in tile_batches]
    else:
        label_batches = [labels[start : start + batch_size] for start in starts]
    return tile_batches, label_batches, count - usable


def _score_output(
    output: np.ndarray,
    labels: np.ndarray | None,
    *,
    expected_classes: int | None,
) -> tuple[float | None, str | None]:
    if labels is None:
        return None, None
    if expected_classes is not None and (output.ndim < 2 or int(output.shape[1]) != expected_classes):
        return None, "model output classes do not match the task; label_accuracy is null"
    if not np.isfinite(output).all():
        return None, "model output is not finite; label_accuracy is null"
    if labels.ndim == 1 and output.ndim == 2 and output.shape[0] == labels.shape[0]:
        predicted = np.argmax(output, axis=1)
        return float(np.mean(predicted == labels)), None
    spatial_match = output.ndim == 4 and tuple(output.shape[2:]) == tuple(labels.shape[1:])
    if labels.ndim == 3 and spatial_match and output.shape[0] == labels.shape[0]:
        predicted = np.argmax(output, axis=1)
        return float(np.mean(predicted == labels)), None
    return None, "model output is not class logits for the loaded labels; label_accuracy is null"


def _chip_task(
    tiles: np.ndarray,
    gsd_m: float | None,
    labels: np.ndarray | None,
) -> tuple[dict[str, object], float | None]:
    bands, height, width = (int(dim) for dim in tiles.shape[1:])
    area = None if gsd_m is None else tile_area_km2(height, width, gsd_m)
    if labels is None:
        kind = "inference"
        num_classes: int | None = None
    elif labels.ndim == 1:
        kind = "classification"
        num_classes = int(labels.max()) + 1 if labels.size else 1
    else:
        kind = "segmentation"
        num_classes = int(labels.max()) + 1 if labels.size else 1
    task: dict[str, object] = {
        "name": "chips",
        "kind": kind,
        "height": height,
        "width": width,
        "bands": bands,
        "num_classes": num_classes,
        "gsd_m": gsd_m,
        "tile_area_km2": area,
        "class_names": [],
        "description": "User-supplied satellite chips.",
    }
    return task, area


def _time_onnx_file(
    path: Path,
    *,
    chips: str | Path | None,
    synthetic_task: str | None,
    counts: list[int],
    precision: str,
    repeats: int,
    warmup: int,
    batch_size: int,
    seed: int,
    layout: str,
    model_layout: ModelLayout,
    gsd_m: float | None,
    scale: float,
    usd_per_cpu_hour: float,
    timer: Timer,
    energy_reader: EnergyReader | None,
) -> list[dict[str, Any]]:
    if not path.is_file():
        raise BenchError(f"ONNX file not found: {path}")
    payload = path.read_bytes()
    task_spec: TaskSpec | None
    if synthetic_task is None:
        if chips is None:
            raise BenchError("chip runs need a chips path")
        loaded = load_chips(chips, layout=layout)
        tiles = _apply_scale(loaded.tiles, scale)
        labels = loaded.labels
        task_dict, area = _chip_task(tiles, gsd_m, labels)
        source = loaded.source
        chip_path: str | None = str(chips)
        task_spec = None
        mode = "chips"
    else:
        task_spec = get_task(synthetic_task)
        tiles, labels = synthetic_batch(task_spec, batch_size, seed)
        task_dict = task_spec.to_dict()
        area = task_spec.tile_area_km2
        source = "synthetic"
        chip_path = None
        mode = "synthetic"
    batches, label_batches, dropped = _complete_batches(tiles, labels, batch_size)
    reader = energy_reader if energy_reader is not None else read_rapl_energy_uj
    expected_classes = None if task_spec is None else task_spec.num_classes
    runs: list[dict[str, Any]] = []
    checked = False
    for count in counts:
        graph = open_onnx(payload, count)
        if not checked:
            require_float_input(graph.type_name)
            nchw_to_model_input(batches[0], graph.shape, layout=model_layout)
            checked = True

        def predict(batch: np.ndarray, current: Any = graph) -> np.ndarray:
            feed = nchw_to_model_input(batch, current.shape, layout=model_layout)
            outputs = current.session.run(None, {current.name: feed})
            return np.asarray(outputs[0])

        samples, last, before, after = time_batches(
            predict,
            batches,
            repeats=repeats,
            warmup=warmup,
            timer=timer,
            energy_reader=reader,
        )
        last_labels = label_batches[(repeats - 1) % len(label_batches)]
        accuracy, score_note = _score_output(last, last_labels, expected_classes=expected_classes)
        total_j, per_tile_j, energy_source = energy_fields(before, after, repeats * batch_size)
        notes = _onnx_notes(
            energy_source=energy_source,
            mode=mode,
            scale=scale,
            gsd_m=gsd_m,
            labels=labels,
            dropped=dropped,
            batch_size=batch_size,
            score_note=score_note,
            scored=accuracy is not None,
        )
        export: dict[str, Any] = {
            "recipe": RECIPE_EXTERNAL,
            "precision": precision,
            "prune_sparsity": 0.0,
            "bands": int(tiles.shape[1]),
            "weight_scales": {},
            "activation_scales": {},
            "onnx_path": str(path),
            "fp32_agreement": None,
            "accuracy_drop": None,
        }
        input_meta: dict[str, object] = {
            "mode": mode,
            "source": source,
            "path": chip_path,
            "layout": layout if mode == "chips" else "nchw",
            "model_layout": model_layout,
            "count": int(tiles.shape[0]),
            "timed_chips": int(tiles.shape[0]) - dropped,
            "bands": int(tiles.shape[1]),
            "height": int(tiles.shape[2]),
            "width": int(tiles.shape[3]),
            "scale": scale,
        }
        runs.append(
            assemble_result(
                task=task_dict,
                model=path.name,
                precision=precision,
                seed=seed,
                batch_size=batch_size,
                warmup=warmup,
                repeats=repeats,
                threads=count,
                prune_sparsity=0.0,
                samples=samples,
                metrics=build_metrics(
                    samples,
                    area_km2=area,
                    usd_per_cpu_hour=usd_per_cpu_hour,
                    energy_total=total_j,
                    energy_per_tile=per_tile_j,
                    energy_source=energy_source,
                    label_accuracy_value=accuracy,
                    fp32_agreement=None,
                    accuracy_drop=None,
                ),
                export=export,
                notes=notes,
                input_meta=input_meta,
            )
        )
    return runs


def _onnx_notes(
    *,
    energy_source: str,
    mode: str,
    scale: float,
    gsd_m: float | None,
    labels: np.ndarray | None,
    dropped: int,
    batch_size: int,
    score_note: str | None,
    scored: bool,
) -> list[str]:
    notes = base_notes(energy_source)
    notes.append("precision is a label for this ONNX file; the graph is not rewritten")
    notes.append("intra_op_num_threads is the ONNX Runtime intra-op pool; inter_op_num_threads is 1")
    if mode == "synthetic":
        notes.append("synthetic microbenchmark: tiles are deterministic noise, not satellite imagery")
        if scored:
            notes.append("label_accuracy is scored against synthetic labels, not a labelled archive")
    else:
        if scored:
            notes.append("label_accuracy is scored against the loaded labels")
        notes.append("chip values are cast to float32")
        if scale != 1.0:
            notes.append(f"chip values were divided by {scale:g}")
        if gsd_m is None:
            notes.append("pass gsd_m to compute tile area and cost per square kilometre")
        if labels is None:
            notes.append("no labels were loaded; label_accuracy is null")
    if dropped:
        notes.append(f"dropped {dropped} chips to keep the timed batch size at {batch_size}")
    if score_note is not None:
        notes.append(score_note)
    return notes


def _format_sweep(result: dict[str, Any]) -> str:
    runs = result["runs"]
    first = runs[0]
    lines = [
        f"input: {first['input']['mode']}",
        f"model: {first['model']}",
        f"precision: {first['precision']}",
        f"warmup: {int(first['warmup'])}",
        f"repeats: {int(first['repeats'])}",
        f"chip_count: {int(first['input']['count'])}",
        "threads  p50_ms    p95_ms    p99_ms    tiles/s   peak_mib  energy",
    ]
    for run in runs:
        metrics = run["metrics"]
        peak_mib = int(metrics["peak_rss_bytes"]) / (1024 * 1024)
        lines.append(
            f"{int(run['threads']):<8d}"
            f"{float(metrics['latency_p50_ms']):<10.4f}"
            f"{float(metrics['latency_p95_ms']):<10.4f}"
            f"{float(metrics['latency_p99_ms']):<10.4f}"
            f"{float(metrics['throughput_tiles_per_s']):<10.3f}"
            f"{peak_mib:<10.2f}"
            f"{metrics['energy_display']}"
        )
    for note in first["notes"]:
        lines.append(f"note: {note}")
    return "\n".join(lines) + "\n"
