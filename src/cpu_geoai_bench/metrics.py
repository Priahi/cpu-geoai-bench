"""Latency, throughput, memory, and cost-per-area reductions."""

from __future__ import annotations

import math
from collections.abc import Sequence

from cpu_geoai_bench.errors import BenchError

# Placeholder rate so the cost column is populated. Override per run.
DEFAULT_USD_PER_CPU_HOUR = 0.04


def percentile(values: Sequence[float], q: float) -> float:
    """Linear percentile. ``q`` is in ``[0, 100]``."""
    if not values:
        raise BenchError("percentile of an empty sample")
    if not 0.0 <= q <= 100.0 or not math.isfinite(q):
        raise BenchError("percentile q must be between 0 and 100")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (q / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def throughput_tiles_per_s(per_tile_latency_ms: Sequence[float]) -> float:
    """Tiles per second from the mean per-tile latency."""
    if not per_tile_latency_ms:
        raise BenchError("throughput needs at least one latency sample")
    mean_ms = sum(float(value) for value in per_tile_latency_ms) / len(per_tile_latency_ms)
    if mean_ms <= 0.0 or not math.isfinite(mean_ms):
        raise BenchError("mean latency must be positive")
    return 1000.0 / mean_ms


def tile_area_km2(height: int, width: int, gsd_m: float) -> float:
    """Ground area of one tile in square kilometres.

    ``gsd_m`` is the ground sample distance in metres per pixel.
    ``area = (height * gsd_m) * (width * gsd_m) / 1e6``.
    """
    if height < 1 or width < 1:
        raise BenchError("tile dimensions must be positive")
    if gsd_m <= 0.0 or not math.isfinite(gsd_m):
        raise BenchError("gsd_m must be a positive finite number")
    return (height * gsd_m) * (width * gsd_m) / 1_000_000.0


def cost_per_km2_usd(latency_p50_ms: float, area_km2: float, usd_per_cpu_hour: float) -> float:
    """USD per square kilometre from p50 latency and a CPU-hour price.

    ``cost = ((latency_p50_ms / 1000) / 3600) * usd_per_cpu_hour / area_km2``.
    One tile is charged as if it occupied one CPU for its p50 latency.
    """
    if latency_p50_ms < 0.0 or not math.isfinite(latency_p50_ms):
        raise BenchError("latency must be a non-negative finite number")
    if area_km2 <= 0.0 or not math.isfinite(area_km2):
        raise BenchError("tile area must be a positive finite number")
    if usd_per_cpu_hour < 0.0 or not math.isfinite(usd_per_cpu_hour):
        raise BenchError("usd_per_cpu_hour must be a non-negative finite number")
    hours = (latency_p50_ms / 1000.0) / 3600.0
    return (hours * usd_per_cpu_hour) / area_km2


def joules_per_km2(joules_per_tile: float, area_km2: float) -> float:
    """Energy intensity of one tile."""
    if joules_per_tile < 0.0 or not math.isfinite(joules_per_tile):
        raise BenchError("joules must be a non-negative finite number")
    if area_km2 <= 0.0 or not math.isfinite(area_km2):
        raise BenchError("tile area must be a positive finite number")
    return joules_per_tile / area_km2
