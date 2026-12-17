"""Command line interface for cpu-geoai-bench."""

from __future__ import annotations

import os

# Pin BLAS pools before NumPy is imported. setdefault keeps an explicit override.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cpu_geoai_bench import __version__
from cpu_geoai_bench.bench import benchmark, format_benchmark
from cpu_geoai_bench.board.compare import pareto_latency, render_markdown
from cpu_geoai_bench.board.plot import render_svg
from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.fit.calculator import DEFAULT_ORBIT_DURATION_S, fit_workload, format_fit
from cpu_geoai_bench.hardware import FINGERPRINT_KEYS, RAPL_UNAVAILABLE_DISPLAY, fingerprint
from cpu_geoai_bench.metrics import DEFAULT_USD_PER_CPU_HOUR
from cpu_geoai_bench.models.registry import MODEL_NAMES
from cpu_geoai_bench.schema import load_runs
from cpu_geoai_bench.tasks import list_tasks


def _write_text(path: str, text: str) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")


def _write_json(path: str, payload: dict[str, Any]) -> None:
    _write_text(path, json.dumps(payload, indent=2) + "\n")


def _format_fingerprint(record: dict[str, object]) -> str:
    lines: list[str] = []
    for key in FINGERPRINT_KEYS:
        value = record[key]
        if isinstance(value, list):
            rendered = ",".join(str(item) for item in value) if value else "none"
        elif value is None:
            rendered = "null"
        elif key == "energy_counter" and value == "unavailable":
            rendered = RAPL_UNAVAILABLE_DISPLAY
        else:
            rendered = str(value)
        lines.append(f"{key}: {rendered}")
    return "\n".join(lines) + "\n"


def _format_catalog() -> str:
    lines = [
        (
            f"{task.name}: kind={task.kind} shape={task.height}x{task.width}x{task.bands} "
            f"classes={task.num_classes} gsd_m={task.gsd_m:g} area_km2={task.tile_area_km2:.6g}"
        )
        for task in list_tasks()
    ]
    lines.append("models: " + ", ".join(MODEL_NAMES))
    return "\n".join(lines) + "\n"


def _parse_threads(value: str) -> list[int]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(part == "" for part in parts):
        raise BenchError("--threads must be a comma-separated list of integers >= 1")
    try:
        return [int(part) for part in parts]
    except ValueError as exc:
        raise BenchError("--threads must be integers") from exc


def _load_runs(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BenchError(f"cannot read {path}: {exc}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BenchError(f"invalid JSON in {path}: {exc}") from exc
    return load_runs(payload)


def _optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    return float(value)


def cmd_run(args: argparse.Namespace) -> int:
    result = benchmark(
        onnx=args.onnx,
        model=args.model,
        chips=args.chips,
        synthetic=args.synthetic,
        task=args.task,
        precision=args.precision,
        device=args.device,
        repeats=args.repeats,
        warmup=args.warmup,
        batch_size=args.batch,
        seed=args.seed,
        threads=_parse_threads(args.threads),
        layout=args.layout,
        model_layout=args.model_layout,
        gsd_m=args.gsd_m,
        scale=args.scale,
        prune_sparsity=args.prune,
        usd_per_cpu_hour=args.usd_per_cpu_hour,
    )
    if args.json_out:
        _write_json(args.json_out, result)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_benchmark(result), end="")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    result = fit_workload(
        args.tiles_per_orbit,
        args.joules_per_tile,
        args.power_budget_w,
        orbit_duration_s=args.orbit_s,
        raw_bytes_per_tile=_optional_float(args.raw_bytes_per_tile),
        product_bytes_per_tile=_optional_float(args.product_bytes_per_tile),
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_fit(result), end="")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    rows = [row for path in args.results for row in _load_runs(Path(path))]
    rows.sort(
        key=lambda row: (
            str(row["task"]["name"]),
            str(row["model"]),
            str(row["precision"]),
            int(row.get("threads", 0)),
        )
    )
    frontier = pareto_latency(rows)
    if args.svg:
        _write_text(args.svg, render_svg(rows, frontier))
    if args.json:
        payload = {
            "rows": rows,
            "pareto_latency": [
                {
                    "task": rows[index]["task"]["name"],
                    "model": rows[index]["model"],
                    "precision": rows[index]["precision"],
                }
                for index in frontier
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(render_markdown(rows), end="")
    return 0


def cmd_hardware(_args: argparse.Namespace) -> int:
    record = fingerprint()
    if _args.json:
        print(json.dumps(record, indent=2))
    else:
        print(_format_fingerprint(record), end="")
    return 0


def cmd_tasks(_args: argparse.Namespace) -> int:
    print(_format_catalog(), end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``cgb`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="cgb",
        description="CPU inference benchmarks for Earth observation ONNX models",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="benchmark an ONNX file or a synthetic microbenchmark")
    run.add_argument("--onnx", default=None, help="path to a user .onnx model")
    run.add_argument("--chips", default=None, help="chip file or directory (.npy, .npz, or GeoTIFF)")
    run.add_argument(
        "--synthetic",
        action="store_true",
        help="time deterministic noise tiles instead of real chips",
    )
    run.add_argument("--task", default=None, help="synthetic task name from `cgb tasks`")
    run.add_argument("--model", default=None, help="built-in model name from `cgb tasks`")
    run.add_argument("--precision", default=None, choices=["fp32", "int8"])
    run.add_argument("--device", default="cpu", help="only 'cpu' is supported")
    run.add_argument("--repeats", type=int, default=10)
    run.add_argument("--warmup", type=int, default=2)
    run.add_argument("--batch", type=int, default=1)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--prune", type=float, default=0.0, help="magnitude-prune fraction in [0, 1)")
    run.add_argument("--usd-per-cpu-hour", type=float, default=DEFAULT_USD_PER_CPU_HOUR)
    run.add_argument(
        "--threads",
        default="1",
        help="ONNX Runtime intra_op_num_threads, or a comma-separated sweep such as 1,2,4",
    )
    run.add_argument(
        "--layout",
        default="auto",
        choices=["auto", "chw", "hwc", "nchw", "nhwc"],
        help="layout of chip arrays on disk",
    )
    run.add_argument(
        "--model-layout",
        default="auto",
        choices=["auto", "nchw", "nhwc"],
        help="layout of the ONNX input",
    )
    run.add_argument("--gsd-m", type=float, default=None, help="metres per pixel, for area and cost")
    run.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="divide chip values by this number after casting to float32",
    )
    run.add_argument("--json", action="store_true", help="print the result JSON")
    run.add_argument("--json-out", default=None, help="write the result JSON to this path")
    run.set_defaults(handler=cmd_run)

    fit = commands.add_parser("fit", help="check a tile workload against a power budget")
    fit.add_argument("--tiles-per-orbit", type=int, required=True)
    fit.add_argument("--joules-per-tile", type=float, required=True)
    fit.add_argument("--power-budget-w", type=float, required=True)
    fit.add_argument("--orbit-s", type=float, default=DEFAULT_ORBIT_DURATION_S)
    fit.add_argument("--raw-bytes-per-tile", default=None)
    fit.add_argument("--product-bytes-per-tile", default=None)
    fit.add_argument("--json", action="store_true")
    fit.set_defaults(handler=cmd_fit)

    report = commands.add_parser("report", help="compare result JSON files")
    report.add_argument("results", nargs="+", help="result files from `cgb run --json-out`")
    report.add_argument("--svg", default=None, help="write an agreement-vs-latency scatter")
    report.add_argument("--json", action="store_true", help="print the comparison as JSON")
    report.set_defaults(handler=cmd_report)

    hardware = commands.add_parser("hardware", help="print the CPU fingerprint")
    hardware.add_argument("--json", action="store_true")
    hardware.set_defaults(handler=cmd_hardware)

    tasks = commands.add_parser("tasks", help="list tasks and models")
    tasks.set_defaults(handler=cmd_tasks)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns a process status code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.handler(args))
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
