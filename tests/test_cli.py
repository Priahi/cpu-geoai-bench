"""CLI smoke coverage for run, fit, report, and hardware."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cpu_geoai_bench.cli import main


def _parse_kv(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in text.splitlines():
        if ": " not in line:
            continue
        key, value = line.split(": ", 1)
        parsed[key] = value
    return parsed


def test_help_and_version() -> None:
    with pytest.raises(SystemExit) as help_exit:
        main(["--help"])
    assert help_exit.value.code == 0
    with pytest.raises(SystemExit) as version_exit:
        main(["--version"])
    assert version_exit.value.code == 0
    assert main(["run"]) == 2


def test_module_help_subprocess() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "cpu_geoai_bench", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "fit" in completed.stdout
    assert "report" in completed.stdout


def test_fit_matches_the_power_budget(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "fit",
            "--tiles-per-orbit",
            "400",
            "--joules-per-tile",
            "0.8",
            "--power-budget-w",
            "15",
        ]
    )
    assert code == 0
    parsed = _parse_kv(capsys.readouterr().out)
    assert parsed["fits"] == "true"
    assert parsed["duty_cycle"] == "0.003951"
    assert parsed["max_tiles_in_budget"] == "101250"


def test_run_report_and_hardware(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    result_path = tmp_path / "run.json"
    svg_path = tmp_path / "pareto.svg"
    code = main(
        [
            "run",
            "--synthetic",
            "--task",
            "smoke-cls",
            "--model",
            "numpy-baseline",
            "--precision",
            "fp32",
            "--device",
            "cpu",
            "--repeats",
            "2",
            "--warmup",
            "1",
            "--json-out",
            str(result_path),
        ]
    )
    assert code == 0
    human = capsys.readouterr().out
    assert "latency_p50_ms:" in human
    assert "cost_per_km2_usd:" in human
    assert "peak_rss_bytes:" in human
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["device"] == "cpu"

    code = main(["report", str(result_path), "--svg", str(svg_path)])
    assert code == 0
    report = capsys.readouterr().out
    assert "Pareto" in report
    assert "numpy-baseline" in report
    assert svg_path.read_text(encoding="utf-8").startswith("<svg")

    code = main(["hardware"])
    assert code == 0
    hardware = capsys.readouterr().out
    assert "cpu_model:" in hardware
    assert "hostname:" not in hardware

    code = main(["tasks"])
    assert code == 0
    catalog = capsys.readouterr().out
    assert "eurosat-rgb:" in catalog
    assert "unet-small" in catalog

    code = main(
        [
            "run",
            "--synthetic",
            "--task",
            "smoke-cls",
            "--model",
            "numpy-baseline",
            "--device",
            "cuda",
        ]
    )
    assert code == 2
    assert "cpu" in capsys.readouterr().err


def test_unknown_task_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "run",
            "--synthetic",
            "--task",
            "not-a-task",
            "--model",
            "numpy-baseline",
            "--repeats",
            "1",
            "--warmup",
            "0",
        ]
    )
    assert code == 2
    assert "unknown task" in capsys.readouterr().err
