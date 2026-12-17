"""JSON shape for a benchmark result."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from cpu_geoai_bench.errors import BenchError

SCHEMA_VERSION = 1

METRIC_KEYS: tuple[str, ...] = (
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "latency_mean_ms",
    "latency_min_ms",
    "latency_max_ms",
    "throughput_tiles_per_s",
    "peak_rss_bytes",
    "rss_after_bytes",
    "tile_area_km2",
    "usd_per_cpu_hour",
    "cost_per_km2_usd",
    "energy_joules_total",
    "energy_joules_per_tile",
    "energy_source",
    "energy_display",
    "joules_per_km2",
    "label_accuracy",
    "fp32_agreement",
    "accuracy_drop",
)

_OPTIONAL_METRICS = frozenset(
    {
        "energy_joules_total",
        "energy_joules_per_tile",
        "joules_per_km2",
        "label_accuracy",
        "fp32_agreement",
        "accuracy_drop",
        "tile_area_km2",
        "cost_per_km2_usd",
    }
)
_STRING_METRICS = frozenset({"energy_source", "energy_display"})


class ResultSchemaError(BenchError):
    """A result file does not match schema version 1."""


def to_plain(value: Any) -> Any:
    """Convert NumPy scalars into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_plain(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
    elif isinstance(value, float):
        number = value
    else:
        return value
    if not math.isfinite(number):
        raise BenchError("refusing to record a non-finite metric")
    return number


def _number(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ResultSchemaError(f"{path} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ResultSchemaError(f"{path} must be finite")
    return number


def _optional_number(value: object, path: str) -> float | None:
    if value is None:
        return None
    return _number(value, path)


def parse_result(data: object) -> dict[str, Any]:
    """Validate a result object and return it."""
    if not isinstance(data, dict):
        raise ResultSchemaError("result must be a JSON object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ResultSchemaError(f"unsupported schema_version {data.get('schema_version')!r}")
    for key in ("task", "model", "precision", "device", "metrics", "hardware", "export"):
        if key not in data:
            raise ResultSchemaError(f"missing {key}")
    task = data["task"]
    if not isinstance(task, dict) or not isinstance(task.get("name"), str):
        raise ResultSchemaError("task.name must be a string")
    if not isinstance(data["model"], str) or not isinstance(data["precision"], str):
        raise ResultSchemaError("model and precision must be strings")
    if data["device"] != "cpu":
        raise ResultSchemaError("device must be 'cpu'")
    metrics = data["metrics"]
    if not isinstance(metrics, dict):
        raise ResultSchemaError("metrics must be an object")
    for key in METRIC_KEYS:
        if key not in metrics:
            raise ResultSchemaError(f"missing metrics.{key}")
        if key in _STRING_METRICS:
            if not isinstance(metrics[key], str) or not metrics[key]:
                raise ResultSchemaError(f"metrics.{key} must be a non-empty string")
        elif key in _OPTIONAL_METRICS:
            _optional_number(metrics[key], f"metrics.{key}")
        else:
            _number(metrics[key], f"metrics.{key}")
    if not isinstance(data["hardware"], dict) or not isinstance(data["export"], dict):
        raise ResultSchemaError("hardware and export must be objects")
    return data


def load_runs(data: object) -> list[dict[str, Any]]:
    """Return one run, or every run inside a thread-sweep document."""
    if isinstance(data, dict) and data.get("kind") == "thread_sweep":
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ResultSchemaError(
                f"unsupported schema_version {data.get('schema_version')!r}"
            )
        runs = data.get("runs")
        if not isinstance(runs, list) or not runs:
            raise ResultSchemaError("thread_sweep runs must be a non-empty list")
        return [parse_result(item) for item in runs]
    return [parse_result(data)]
