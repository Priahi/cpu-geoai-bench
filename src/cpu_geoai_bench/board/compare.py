"""Pareto comparison of benchmark rows.

A row is dominated when another row has agreement at least as high and
latency strictly lower, or latency at most as high and agreement strictly
higher. Rows with a null agreement are left off the frontier.
"""

from __future__ import annotations

from collections.abc import Sequence


def nondominated(points: Sequence[tuple[float, float]]) -> list[int]:
    """Indices that maximize the first value and minimize the second.

    Identical points are both kept: neither strictly dominates the other.
    """
    kept: list[int] = []
    for index, (score, cost) in enumerate(points):
        dominated = False
        for other_index, (other_score, other_cost) in enumerate(points):
            if index == other_index:
                continue
            if other_score >= score and other_cost <= cost and (other_score > score or other_cost < cost):
                dominated = True
                break
        if not dominated:
            kept.append(index)
    return kept


def pareto_latency(rows: Sequence[dict[str, object]]) -> list[int]:
    """Frontier indices for higher ``fp32_agreement`` and lower p50 latency."""
    usable: list[tuple[int, float, float]] = []
    for index, row in enumerate(rows):
        metrics = row["metrics"]
        if not isinstance(metrics, dict):
            continue
        agreement = metrics.get("fp32_agreement")
        latency = metrics.get("latency_p50_ms")
        if agreement is None or latency is None:
            continue
        if isinstance(agreement, bool) or isinstance(latency, bool):
            continue
        if isinstance(agreement, (int, float)) and isinstance(latency, (int, float)):
            usable.append((index, float(agreement), float(latency)))
    chosen = nondominated([(score, cost) for _index, score, cost in usable])
    return [usable[index][0] for index in chosen]


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", "/")


def render_markdown(rows: Sequence[dict[str, object]]) -> str:
    """Markdown table plus the latency Pareto set."""
    header = (
        "| task | model | precision | threads | p50 ms | p95 ms | p99 ms | tiles/s "
        "| peak RSS MiB | USD/km2 | label acc | fp32 agreement | accuracy drop |"
    )
    rule = "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    body: list[str] = [header, rule]
    for row in rows:
        metrics = row["metrics"]
        if not isinstance(metrics, dict):
            continue
        task = row["task"]
        task_name = task["name"] if isinstance(task, dict) else ""
        peak = metrics["peak_rss_bytes"]
        peak_mib = float(peak) / (1024 * 1024) if isinstance(peak, (int, float)) else ""
        cells = [
            _cell(task_name),
            _cell(row.get("model")),
            _cell(row.get("precision")),
            _cell(row.get("threads")),
            _cell(metrics.get("latency_p50_ms")),
            _cell(metrics.get("latency_p95_ms")),
            _cell(metrics.get("latency_p99_ms")),
            _cell(metrics.get("throughput_tiles_per_s")),
            f"{peak_mib:.3f}" if isinstance(peak_mib, float) else "",
            _cell(metrics.get("cost_per_km2_usd")),
            _cell(metrics.get("label_accuracy")),
            _cell(metrics.get("fp32_agreement")),
            _cell(metrics.get("accuracy_drop")),
        ]
        body.append("| " + " | ".join(cells) + " |")
    frontier = pareto_latency(rows)
    lines = ["# cpu-geoai-bench comparison", "", *body, "", "## Pareto (higher fp32 agreement, lower p50 latency)"]
    if not frontier:
        lines.append("No row has a paired fp32 agreement.")
    else:
        for index in frontier:
            row = rows[index]
            task = row["task"]
            task_name = task["name"] if isinstance(task, dict) else ""
            lines.append(f"- {task_name} / {row.get('model')} / {row.get('precision')}")
    hardware_lines = ["", "## Hardware"]
    seen: set[str] = set()
    for row in rows:
        hardware = row.get("hardware")
        if not isinstance(hardware, dict):
            continue
        cpu_model = str(hardware.get("cpu_model", "unknown"))
        machine = str(hardware.get("machine", "unknown"))
        label = f"{cpu_model} ({machine})"
        if label in seen:
            continue
        seen.add(label)
        hardware_lines.append(f"- {label}")
    if len(hardware_lines) == 2:
        hardware_lines.append("- unknown")
    return "\n".join([*lines, *hardware_lines]) + "\n"
