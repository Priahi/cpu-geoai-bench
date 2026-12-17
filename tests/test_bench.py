"""ONNX chip benchmarks, synthetic mode, and thread sweeps."""

import json
from pathlib import Path

import numpy as np
import pytest

from cpu_geoai_bench.bench import benchmark, format_benchmark
from cpu_geoai_bench.cli import main
from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.models.onnx_adapter import export_baseline_onnx
from cpu_geoai_bench.schema import load_runs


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


def _write_classifier(path: Path, bands: int = 3, classes: int = 4) -> None:
    weight = np.zeros((bands, classes), dtype=np.float32)
    weight[0, 0] = 1.0
    bias = np.zeros((classes,), dtype=np.float32)
    payload = export_baseline_onnx(
        weight,
        bias,
        kind="classification",
        precision="fp32",
        input_scale=None,
        weight_scale=None,
    )
    path.write_bytes(payload)


def test_chip_benchmark_reports_percentiles_and_rapl_gap(tmp_path: Path) -> None:
    model = tmp_path / "tiny.onnx"
    _write_classifier(model)
    chips = tmp_path / "chips"
    chips.mkdir()
    for index in range(2):
        np.save(chips / f"{index}.npy", np.full((3, 8, 8), index, dtype=np.float32))
    np.save(chips / "labels.npy", np.array([0, 1], dtype=np.int64))
    result = benchmark(
        onnx=str(model),
        chips=chips,
        repeats=4,
        warmup=1,
        batch_size=1,
        threads=(1, 2),
        gsd_m=10.0,
        timer=_Clock(0.002),
        energy_reader=_Energy([None, None, None, None]),
    )
    assert result["kind"] == "thread_sweep"
    assert result["threads"] == [1, 2]
    first = result["runs"][0]
    assert first["input"]["mode"] == "chips"
    assert first["input"]["count"] == 2
    assert first["warmup"] == 1
    assert len(first["latency_ms"]) == 4
    assert first["metrics"]["latency_p50_ms"] == pytest.approx(2.0)
    assert first["metrics"]["latency_p95_ms"] == pytest.approx(2.0)
    assert first["metrics"]["latency_p99_ms"] == pytest.approx(2.0)
    assert first["metrics"]["throughput_tiles_per_s"] == pytest.approx(500.0)
    assert first["metrics"]["peak_rss_bytes"] > 0
    assert first["threads"] == 1
    assert result["runs"][1]["threads"] == 2
    assert first["metrics"]["energy_display"] == "N/A (RAPL unavailable)"
    assert first["metrics"]["cost_per_km2_usd"] is not None
    assert first["metrics"]["label_accuracy"] == pytest.approx(0.0)
    text = format_benchmark(result)
    assert "N/A (RAPL unavailable)" in text
    assert "threads  p50_ms" in text
    loaded = load_runs(json.loads(json.dumps(result)))
    assert len(loaded) == 2


def test_synthetic_flag_is_required_and_builtin_still_runs() -> None:
    with pytest.raises(BenchError, match="synthetic"):
        benchmark(model="numpy-baseline", task="smoke-cls")
    result = benchmark(
        model="numpy-baseline",
        synthetic=True,
        task="smoke-cls",
        repeats=1,
        warmup=0,
        timer=_Clock(0.004),
        energy_reader=_Energy([1_000_000, 3_000_000]),
    )
    assert result["input"]["mode"] == "synthetic"
    assert result["metrics"]["latency_p50_ms"] == pytest.approx(4.0)
    assert result["metrics"]["energy_source"] == "intel-rapl"
    assert result["metrics"]["energy_display"].endswith("J/tile")


def test_cli_runs_user_onnx_on_chips(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model = tmp_path / "tiny.onnx"
    _write_classifier(model)
    chips = tmp_path / "chips"
    chips.mkdir()
    np.save(chips / "a.npy", np.zeros((8, 8, 3), dtype=np.float32))
    out = tmp_path / "run.json"
    code = main(
        [
            "run",
            "--onnx",
            str(model),
            "--chips",
            str(chips),
            "--layout",
            "hwc",
            "--repeats",
            "2",
            "--warmup",
            "1",
            "--threads",
            "1",
            "--json-out",
            str(out),
        ]
    )
    assert code == 0
    human = capsys.readouterr().out
    assert "input: chips" in human
    assert "energy: " in human
    assert "latency_p99_ms:" in human
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["model"] == "tiny.onnx"
    assert payload["precision"] == "external"
    assert payload["metrics"]["label_accuracy"] is None
    assert payload["metrics"]["tile_area_km2"] is None
