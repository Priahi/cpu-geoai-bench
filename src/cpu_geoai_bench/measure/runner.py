"""Time a prepared model and attach hardware, cost, and accuracy fields."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from cpu_geoai_bench import __version__
from cpu_geoai_bench.errors import BenchError, assert_never
from cpu_geoai_bench.export.recipe import parse_precision
from cpu_geoai_bench.hardware import (
    current_rss_bytes,
    energy_display,
    fingerprint,
    peak_rss_bytes,
    rapl_unavailable_note,
    read_rapl_energy_uj,
)
from cpu_geoai_bench.metrics import (
    DEFAULT_USD_PER_CPU_HOUR,
    cost_per_km2_usd,
    joules_per_km2,
    percentile,
    throughput_tiles_per_s,
)
from cpu_geoai_bench.models.base import InferenceModel
from cpu_geoai_bench.models.registry import build_model
from cpu_geoai_bench.schema import SCHEMA_VERSION, to_plain
from cpu_geoai_bench.tasks import TaskSpec, get_task
from cpu_geoai_bench.tiles import synthetic_batch

ModelFactory = Callable[[TaskSpec, str], InferenceModel]
EnergyReader = Callable[[], int | None]
Timer = Callable[[], float]
Predict = Callable[[np.ndarray], np.ndarray]


def check_run_args(
    *,
    repeats: int,
    warmup: int,
    batch_size: int,
    seed: int,
    usd_per_cpu_hour: float,
    device: str,
) -> None:
    """Reject caller arguments that cannot produce a result."""
    if device != "cpu":
        raise BenchError("cpu-geoai-bench only runs on device 'cpu'")
    if repeats < 1:
        raise BenchError("repeats must be >= 1")
    if warmup < 0:
        raise BenchError("warmup must be >= 0")
    if batch_size < 1:
        raise BenchError("batch size must be >= 1")
    if seed < 0:
        raise BenchError("seed must be >= 0")
    if usd_per_cpu_hour < 0.0:
        raise BenchError("usd_per_cpu_hour must be >= 0")


def _check_logits(logits: np.ndarray, labels: np.ndarray, task: TaskSpec) -> None:
    if not np.isfinite(logits).all():
        raise BenchError("logits must be finite")
    expected: tuple[int, ...]
    if task.kind == "classification":
        expected = (int(labels.shape[0]), task.num_classes)
    elif task.kind == "segmentation":
        expected = (int(labels.shape[0]), task.num_classes, task.height, task.width)
    else:
        assert_never(task.kind)
    if tuple(logits.shape) != expected:
        raise BenchError(f"expected logits {expected}, got {tuple(logits.shape)}")


def label_accuracy(logits: np.ndarray, labels: np.ndarray, task: TaskSpec) -> float:
    """Fraction of classification labels or segmentation pixels that match."""
    _check_logits(logits, labels, task)
    predicted = np.argmax(logits, axis=1)
    return float(np.mean(predicted == labels))


def prediction_agreement(left: np.ndarray, right: np.ndarray, task: TaskSpec) -> float:
    """Fraction of argmax decisions shared by two logit tensors."""
    if tuple(left.shape) != tuple(right.shape):
        raise BenchError(f"reference logits shape {right.shape} != measured {left.shape}")
    _check_logits(left, _dummy_labels(left, task), task)
    _check_logits(right, _dummy_labels(right, task), task)
    return float(np.mean(np.argmax(left, axis=1) == np.argmax(right, axis=1)))


def _dummy_labels(logits: np.ndarray, task: TaskSpec) -> np.ndarray:
    """Labels used only to reuse the logit shape check."""
    if task.kind == "classification":
        return np.zeros((logits.shape[0],), dtype=np.int64)
    if task.kind == "segmentation":
        return np.zeros((logits.shape[0], task.height, task.width), dtype=np.int64)
    assert_never(task.kind)


def energy_fields(
    before: int | None,
    after: int | None,
    tiles_scored: int,
) -> tuple[float | None, float | None, str]:
    """Package joules across the timed window, or an unavailable marker."""
    if before is None or after is None or after < before or tiles_scored < 1:
        return None, None, "unavailable"
    total = (after - before) / 1_000_000.0
    return total, total / tiles_scored, "intel-rapl"


def time_batches(
    predict: Predict,
    batches: Sequence[np.ndarray],
    *,
    repeats: int,
    warmup: int,
    timer: Timer,
    energy_reader: EnergyReader,
) -> tuple[list[float], np.ndarray, int | None, int | None]:
    """Warm up, then time ``repeats`` batch calls. Warmup is outside the RAPL window."""
    if not batches:
        raise BenchError("no batches to time")
    batch_size = int(batches[0].shape[0])
    for index in range(warmup):
        predict(batches[index % len(batches)])
    before = energy_reader()
    samples: list[float] = []
    last: np.ndarray | None = None
    for index in range(repeats):
        batch = batches[index % len(batches)]
        started = timer()
        last = predict(batch)
        elapsed_ms = (timer() - started) * 1000.0
        if elapsed_ms < 0.0:
            raise BenchError("timer moved backwards")
        samples.append(elapsed_ms / batch_size)
    after = energy_reader()
    if last is None:
        raise BenchError("benchmark produced no output")
    return samples, last, before, after


def build_metrics(
    samples: Sequence[float],
    *,
    area_km2: float | None,
    usd_per_cpu_hour: float,
    energy_total: float | None,
    energy_per_tile: float | None,
    energy_source: str,
    label_accuracy_value: float | None,
    fp32_agreement: float | None,
    accuracy_drop: float | None,
) -> dict[str, Any]:
    """Percentiles, throughput, memory, cost, and energy for one timed run."""
    p50 = percentile(samples, 50)
    p95 = percentile(samples, 95)
    p99 = percentile(samples, 99)
    mean_ms = sum(float(value) for value in samples) / len(samples)
    joules_area = None
    if energy_per_tile is not None and area_km2 is not None:
        joules_area = joules_per_km2(energy_per_tile, area_km2)
    cost = None if area_km2 is None else cost_per_km2_usd(p50, area_km2, usd_per_cpu_hour)
    return {
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "latency_p99_ms": p99,
        "latency_mean_ms": mean_ms,
        "latency_min_ms": min(samples),
        "latency_max_ms": max(samples),
        "throughput_tiles_per_s": throughput_tiles_per_s(samples),
        "peak_rss_bytes": peak_rss_bytes(),
        "rss_after_bytes": current_rss_bytes(),
        "tile_area_km2": area_km2,
        "usd_per_cpu_hour": usd_per_cpu_hour,
        "cost_per_km2_usd": cost,
        "energy_joules_total": energy_total,
        "energy_joules_per_tile": energy_per_tile,
        "energy_source": energy_source,
        "energy_display": energy_display(energy_per_tile, energy_source),
        "joules_per_km2": joules_area,
        "label_accuracy": label_accuracy_value,
        "fp32_agreement": fp32_agreement,
        "accuracy_drop": accuracy_drop,
    }


def assemble_result(
    *,
    task: dict[str, object],
    model: str,
    precision: str,
    seed: int,
    batch_size: int,
    warmup: int,
    repeats: int,
    threads: int,
    prune_sparsity: float,
    samples: Sequence[float],
    metrics: dict[str, Any],
    export: dict[str, Any],
    notes: list[str],
    input_meta: dict[str, object],
) -> dict[str, Any]:
    """JSON-safe result document for one thread count."""
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": "cpu-geoai-bench",
        "tool_version": __version__,
        "task": task,
        "model": model,
        "precision": precision,
        "device": "cpu",
        "seed": seed,
        "batch_size": batch_size,
        "warmup": warmup,
        "repeats": repeats,
        "threads": threads,
        "prune_sparsity": prune_sparsity,
        "latency_ms": list(samples),
        "metrics": metrics,
        "hardware": fingerprint(),
        "export": export,
        "input": input_meta,
        "notes": notes,
    }
    return to_plain(result)


def base_notes(energy_source: str) -> list[str]:
    """Notes shared by synthetic and chip runs."""
    notes = [
        "peak_rss_bytes is the process resident high-water mark and includes runtime startup",
        "per-tile latency is batch wall time divided by batch size",
        "warmup calls are not included in latency or energy",
    ]
    if energy_source != "intel-rapl":
        notes.append(rapl_unavailable_note())
    return notes


def run_benchmark(
    task: str,
    model: str,
    precision: str,
    device: str = "cpu",
    *,
    repeats: int = 10,
    warmup: int = 2,
    batch_size: int = 1,
    seed: int = 0,
    prune_sparsity: float = 0.0,
    usd_per_cpu_hour: float = DEFAULT_USD_PER_CPU_HOUR,
    threads: int = 1,
    onnx_path: str | None = None,
    timer: Timer = time.perf_counter,
    energy_reader: EnergyReader | None = None,
    model_factory: ModelFactory | None = None,
) -> dict[str, Any]:
    """Run the synthetic-tile microbenchmark and return a result dict.

    Tiles come from :func:`cpu_geoai_bench.tiles.synthetic_batch`. This is the
    noise-tile mode. Real chips go through :func:`cpu_geoai_bench.bench.benchmark`.
    """
    check_run_args(
        repeats=repeats,
        warmup=warmup,
        batch_size=batch_size,
        seed=seed,
        usd_per_cpu_hour=usd_per_cpu_hour,
        device=device,
    )
    parsed_precision = parse_precision(precision)
    task_spec = get_task(task)

    def make(spec: TaskSpec, prec: str) -> InferenceModel:
        if model_factory is not None:
            return model_factory(spec, prec)
        return build_model(
            model,
            spec,
            prec,
            prune_sparsity=prune_sparsity,
            threads=threads,
            onnx_path=onnx_path,
        )

    measured = make(task_spec, parsed_precision)
    tiles, labels = synthetic_batch(task_spec, batch_size, seed)
    measured.prepare(tiles)
    reader = energy_reader if energy_reader is not None else read_rapl_energy_uj
    samples, last_logits, energy_before, energy_after = time_batches(
        measured.predict,
        [tiles],
        repeats=repeats,
        warmup=warmup,
        timer=timer,
        energy_reader=reader,
    )
    accuracy = label_accuracy(last_logits, labels, task_spec)
    agreement: float | None
    drop: float | None
    if parsed_precision == "fp32":
        agreement = 1.0
        drop = 0.0
    elif measured.supports_fp32_reference:
        reference = make(task_spec, "fp32")
        reference.prepare(tiles)
        agreement = prediction_agreement(last_logits, reference.predict(tiles), task_spec)
        drop = 1.0 - agreement
    else:
        agreement = None
        drop = None

    total_j, per_tile_j, energy_source = energy_fields(
        energy_before, energy_after, repeats * batch_size
    )
    export = measured.export_record()
    export["fp32_agreement"] = agreement
    export["accuracy_drop"] = drop
    notes = base_notes(energy_source)
    notes.append("synthetic microbenchmark: tiles are deterministic noise, not satellite imagery")
    notes.append("label_accuracy is scored against synthetic labels, not a labelled archive")
    if parsed_precision == "int8":
        notes.append(
            "int8 scales are per-tensor max-abs on this batch; weights are fake-quantized during calibration"
        )
    if agreement is None:
        notes.append("no paired fp32 reference; fp32_agreement and accuracy_drop are null")
    input_meta: dict[str, object] = {
        "mode": "synthetic",
        "source": "synthetic",
        "path": None,
        "layout": "nchw",
        "model_layout": "nchw",
        "count": int(tiles.shape[0]),
        "timed_chips": int(tiles.shape[0]),
        "bands": task_spec.bands,
        "height": task_spec.height,
        "width": task_spec.width,
        "scale": 1.0,
    }
    return assemble_result(
        task=task_spec.to_dict(),
        model=measured.name,
        precision=parsed_precision,
        seed=seed,
        batch_size=batch_size,
        warmup=warmup,
        repeats=repeats,
        threads=threads,
        prune_sparsity=prune_sparsity,
        samples=samples,
        metrics=build_metrics(
            samples,
            area_km2=task_spec.tile_area_km2,
            usd_per_cpu_hour=usd_per_cpu_hour,
            energy_total=total_j,
            energy_per_tile=per_tile_j,
            energy_source=energy_source,
            label_accuracy_value=accuracy,
            fp32_agreement=agreement,
            accuracy_drop=drop,
        ),
        export=export,
        notes=notes,
        input_meta=input_meta,
    )


def format_result(result: dict[str, Any]) -> str:
    """Key/value summary of one run."""
    metrics = result["metrics"]

    def optional(value: object) -> str:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "null"
        return f"{value:.6f}"

    def optional_cost(value: object) -> str:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "null"
        return f"{value:.6e}"

    lines = [
        f"input: {result['input']['mode']}",
        f"task: {result['task']['name']}",
        f"model: {result['model']}",
        f"precision: {result['precision']}",
        f"device: {result['device']}",
        f"threads: {int(result['threads'])}",
        f"warmup: {int(result['warmup'])}",
        f"repeats: {int(result['repeats'])}",
        f"latency_p50_ms: {float(metrics['latency_p50_ms']):.6f}",
        f"latency_p95_ms: {float(metrics['latency_p95_ms']):.6f}",
        f"latency_p99_ms: {float(metrics['latency_p99_ms']):.6f}",
        f"throughput_tiles_per_s: {float(metrics['throughput_tiles_per_s']):.6f}",
        f"peak_rss_bytes: {int(metrics['peak_rss_bytes'])}",
        f"cost_per_km2_usd: {optional_cost(metrics['cost_per_km2_usd'])}",
        f"label_accuracy: {optional(metrics['label_accuracy'])}",
        f"fp32_agreement: {optional(metrics['fp32_agreement'])}",
        f"accuracy_drop: {optional(metrics['accuracy_drop'])}",
        f"energy: {metrics['energy_display']}",
        f"cpu_model: {result['hardware']['cpu_model']}",
    ]
    for note in result["notes"]:
        lines.append(f"note: {note}")
    return "\n".join(lines) + "\n"
