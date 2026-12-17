"""Metric reductions."""

import math

import pytest

from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.metrics import (
    cost_per_km2_usd,
    joules_per_km2,
    percentile,
    throughput_tiles_per_s,
    tile_area_km2,
)
from cpu_geoai_bench.tasks import get_task


def test_percentile_endpoints_and_midpoint() -> None:
    assert percentile([4.0], 50) == 4.0
    assert percentile([0.0, 10.0], 0) == 0.0
    assert percentile([0.0, 10.0], 100) == 10.0
    assert percentile([0.0, 10.0], 50) == pytest.approx(5.0)
    assert percentile([0.0, 10.0, 20.0], 50) == pytest.approx(10.0)
    assert percentile([0.0, 10.0], 95) == pytest.approx(9.5)


def test_percentile_rejects_empty_and_out_of_range() -> None:
    with pytest.raises(BenchError):
        percentile([], 50)
    with pytest.raises(BenchError):
        percentile([1.0], -1)
    with pytest.raises(BenchError):
        percentile([1.0], math.nan)


def test_throughput_from_mean_latency() -> None:
    assert throughput_tiles_per_s([2.0, 2.0]) == pytest.approx(500.0)
    with pytest.raises(BenchError):
        throughput_tiles_per_s([0.0])


def test_cost_of_one_cpu_hour_on_one_square_kilometre() -> None:
    # 3_600_000 ms is one hour. $2/CPU-hour over 1 km² is $2/km².
    assert cost_per_km2_usd(3_600_000, 1.0, 2.0) == pytest.approx(2.0)


def test_cost_rejects_bad_inputs() -> None:
    with pytest.raises(BenchError):
        cost_per_km2_usd(-1.0, 1.0, 1.0)
    with pytest.raises(BenchError):
        cost_per_km2_usd(1.0, 0.0, 1.0)
    with pytest.raises(BenchError):
        cost_per_km2_usd(1.0, 1.0, -0.1)


def test_eurosat_tile_area() -> None:
    task = get_task("eurosat-rgb")
    assert task.tile_area_km2 == pytest.approx(0.4096)
    assert tile_area_km2(64, 64, 10.0) == pytest.approx(0.4096)


def test_joules_per_area() -> None:
    assert joules_per_km2(0.8, 0.4) == pytest.approx(2.0)
