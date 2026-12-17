"""Dependency-free SVG scatter of agreement against latency."""

from __future__ import annotations

from collections.abc import Sequence


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_svg(rows: Sequence[dict[str, object]], pareto_indices: Sequence[int]) -> str:
    """Scatter p50 latency (x) against fp32 agreement (y)."""
    width = 680
    height = 440
    left = 64
    top = 48
    plot_w = 580
    plot_h = 340
    points: list[tuple[int, float, float]] = []
    for index, row in enumerate(rows):
        metrics = row["metrics"]
        if not isinstance(metrics, dict):
            continue
        agreement = metrics.get("fp32_agreement")
        latency = metrics.get("latency_p50_ms")
        if isinstance(agreement, bool) or isinstance(latency, bool):
            continue
        if isinstance(agreement, (int, float)) and isinstance(latency, (int, float)):
            points.append((index, float(latency), float(agreement)))
    frontier = set(pareto_indices)
    if points:
        xs = [item[1] for item in points]
        min_x = min(xs)
        max_x = max(xs)
        span = max_x - min_x
        if span <= 0.0:
            min_x -= 0.5
            max_x += 0.5
        else:
            pad = span * 0.08
            min_x -= pad
            max_x += pad
    else:
        min_x, max_x = 0.0, 1.0

    def x_of(value: float) -> float:
        return left + (value - min_x) / (max_x - min_x) * plot_w

    def y_of(value: float) -> float:
        clamped = min(1.0, max(0.0, value))
        return top + (1.0 - clamped) * plot_h

    circles: list[str] = []
    for index, latency, agreement in points:
        fill = "#9a3412" if index in frontier else "#64748b"
        circles.append(
            f'<circle cx="{x_of(latency):.2f}" cy="{y_of(agreement):.2f}" r="5" fill="{fill}"/>'
        )
    title = _escape("fp32 agreement vs latency")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="28" font-family="sans-serif" font-size="16">{title}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#1f2937"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#1f2937"/>',
        f'<text x="{left}" y="{height - 16}" font-family="sans-serif" font-size="12">latency p50 (ms)</text>',
        f'<text x="16" y="{top + 12}" font-family="sans-serif" font-size="12">fp32 agreement</text>',
        *circles,
        "</svg>",
    ]
    return "\n".join(parts) + "\n"
