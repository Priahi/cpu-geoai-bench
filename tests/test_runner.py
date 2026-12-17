"""Benchmark loop, injected clock, and result schema."""

import json

import numpy as np
import pytest

from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.measure.runner import run_benchmark
from cpu_geoai_bench.schema import parse_result
from cpu_geoai_bench.tasks import TaskSpec


class _Clock:
    def __init__(self, step: float) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class _Energy:
    def __init__(self, samples: list[int | None]) -> None:
        self.samples = list(samples)

    def __call__(self) -> int | None:
        return self.samples.pop(0)


class _Counter:
    def __init__(self, task: TaskSpec) -> None:
        self.name = "counter"
        self.precision = "fp32"
        self.supports_fp32_reference = True
        self.task = task
        self.prepares = 0
        self.predicts = 0

    def prepare(self, tiles: np.ndarray) -> None:
        self.prepares += 1

    def predict(self, tiles: np.ndarray) -> np.ndarray:
        self.predicts += 1
        if self.task.kind == "classification":
            return np.zeros((tiles.shape[0], self.task.num_classes), dtype=np.float32)
        return np.zeros(
            (tiles.shape[0], self.task.num_classes, self.task.height, self.task.width),
            dtype=np.float32,
        )

    def export_record(self) -> dict[str, object]:
        return {
            "recipe": "fp32-reference",
            "precision": "fp32",
            "prune_sparsity": 0.0,
            "bands": self.task.bands,
            "weight_scales": {},
            "activation_scales": {},
        }


def test_clock_and_energy_injection() -> None:
    result = run_benchmark(
        "smoke-cls",
        "numpy-baseline",
        "fp32",
        repeats=4,
        warmup=0,
        batch_size=2,
        seed=1,
        usd_per_cpu_hour=3.6,
        timer=_Clock(0.004),
        energy_reader=_Energy([1_000_000, 5_000_000]),
    )
    # Each timed predict advances the clock once on entry and once on exit: 4 ms.
    # Per-tile latency divides by the batch of 2.
    assert result["metrics"]["latency_p50_ms"] == pytest.approx(2.0)
    assert result["metrics"]["throughput_tiles_per_s"] == pytest.approx(500.0)
    assert result["metrics"]["energy_joules_total"] == pytest.approx(4.0)
    assert result["metrics"]["energy_joules_per_tile"] == pytest.approx(4.0 / 8.0)
    assert result["metrics"]["latency_p99_ms"] == pytest.approx(2.0)
    assert result["metrics"]["energy_source"] == "intel-rapl"
    assert result["metrics"]["energy_display"].endswith("J/tile")
    assert result["input"]["mode"] == "synthetic"
    assert result["metrics"]["fp32_agreement"] == 1.0
    assert result["metrics"]["accuracy_drop"] == 0.0
    area = result["metrics"]["tile_area_km2"]
    expected_cost = ((2.0 / 1000.0) / 3600.0) * 3.6 / area
    assert result["metrics"]["cost_per_km2_usd"] == pytest.approx(expected_cost)
    parse_result(result)
    json.dumps(result)


def test_wrapped_energy_counter_is_unavailable() -> None:
    result = run_benchmark(
        "smoke-cls",
        "numpy-baseline",
        "fp32",
        repeats=1,
        warmup=0,
        timer=_Clock(0.001),
        energy_reader=_Energy([50, 10]),
    )
    assert result["metrics"]["energy_source"] == "unavailable"
    assert result["metrics"]["energy_display"] == "N/A (RAPL unavailable)"
    assert any("RAPL unavailable" in note for note in result["notes"])
    assert result["metrics"]["energy_joules_per_tile"] is None
    assert result["metrics"]["joules_per_km2"] is None


def test_warmup_is_not_part_of_the_timed_repeats() -> None:
    holder: dict[str, _Counter] = {}

    def factory(task: TaskSpec, precision: str) -> _Counter:
        del precision
        model = _Counter(task)
        holder["model"] = model
        return model

    result = run_benchmark(
        "smoke-cls",
        "counter",
        "fp32",
        repeats=4,
        warmup=3,
        timer=_Clock(0.002),
        energy_reader=_Energy([0, 0]),
        model_factory=factory,
    )
    assert holder["model"].prepares == 1
    assert holder["model"].predicts == 7
    assert len(result["latency_ms"]) == 4
    assert result["model"] == "counter"


def test_bad_logits_and_device_are_rejected() -> None:
    def factory(task: TaskSpec, precision: str) -> _Counter:
        del precision

        class Broken(_Counter):
            def predict(self, tiles: np.ndarray) -> np.ndarray:
                return np.zeros((1,), dtype=np.float32)

        return Broken(task)

    with pytest.raises(BenchError):
        run_benchmark(
            "smoke-cls",
            "counter",
            "fp32",
            repeats=1,
            warmup=0,
            timer=_Clock(0.001),
            energy_reader=_Energy([None, None]),
            model_factory=factory,
        )
    with pytest.raises(BenchError):
        run_benchmark("smoke-cls", "numpy-baseline", "fp32", device="cuda")
    with pytest.raises(BenchError):
        run_benchmark("smoke-cls", "numpy-baseline", "fp32", repeats=0)


def test_int8_drop_is_bounded_and_repeatable() -> None:
    kwargs = {
        "repeats": 1,
        "warmup": 0,
        "seed": 11,
        "timer": _Clock(0.003),
        "energy_reader": _Energy([0, 0, 0, 0]),
    }
    first = run_benchmark("smoke-seg", "numpy-baseline", "int8", **kwargs)
    second = run_benchmark("smoke-seg", "numpy-baseline", "int8", **kwargs)
    assert 0.0 <= first["metrics"]["label_accuracy"] <= 1.0
    assert first["metrics"]["accuracy_drop"] == pytest.approx(second["metrics"]["accuracy_drop"])
    assert 0.0 <= first["metrics"]["accuracy_drop"] <= 1.0
    assert first["metrics"]["fp32_agreement"] == pytest.approx(1.0 - first["metrics"]["accuracy_drop"])
    assert first["export"]["bands"] == 4
    assert "symmetric-per-tensor-int8" in first["export"]["recipe"]


def test_real_task_shape_runs_on_cpu() -> None:
    result = run_benchmark(
        "eurosat-rgb",
        "numpy-baseline",
        "fp32",
        repeats=1,
        warmup=0,
        timer=_Clock(0.002),
        energy_reader=_Energy([None, None]),
    )
    assert result["task"]["height"] == 64
    assert result["task"]["bands"] == 3
    assert result["device"] == "cpu"
    assert result["metrics"]["peak_rss_bytes"] > 0
