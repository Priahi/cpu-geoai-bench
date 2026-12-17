"""Pareto frontier and report rendering."""

from cpu_geoai_bench.board.compare import nondominated, pareto_latency, render_markdown
from cpu_geoai_bench.board.plot import render_svg


def test_nondominated_keeps_ties_and_drops_worse_points() -> None:
    points = [
        (0.90, 10.0),
        (0.80, 12.0),
        (0.95, 11.0),
        (0.90, 10.0),
    ]
    # (0.80, 12) is worse on both axes than either copy of (0.90, 10).
    # The two copies of (0.90, 10) do not strictly dominate each other.
    # (0.95, 11) trades a higher score for a higher cost.
    assert nondominated(points) == [0, 2, 3]


def test_markdown_and_svg_mark_the_frontier() -> None:
    rows = [
        _row("slow", 0.99, 5.0),
        _row("fast", 0.10, 1.0),
        _row("mid", 0.50, 4.0),
    ]
    # fast is not dominated (best latency). slow is not dominated (best agreement).
    # mid is worse than slow on agreement and worse than fast on latency, but not
    # dominated by either single point unless one beats it on both axes.
    # slow: 0.99, 5. fast: 0.10, 1. mid: 0.50, 4.
    # mid vs slow: slow has higher agreement but higher latency, so mid stays.
    # mid vs fast: fast has lower latency but lower agreement, so mid stays.
    assert pareto_latency(rows) == [0, 1, 2]
    dominated = [*rows, _row("worse", 0.40, 4.5)]
    assert pareto_latency(dominated) == [0, 1, 2]
    text = render_markdown(rows)
    assert "Pareto" in text
    assert "slow" in text
    assert "USD/km2" in text
    svg = render_svg(rows, pareto_latency(rows))
    assert svg.startswith("<svg")
    assert svg.strip().endswith("</svg>")
    assert svg.count("<circle") == 3
    assert svg.count('fill="#9a3412"') == 3


def _row(name: str, agreement: float, latency: float) -> dict[str, object]:
    return {
        "task": {"name": "smoke-cls"},
        "model": name,
        "precision": "fp32",
        "metrics": {
            "latency_p50_ms": latency,
            "latency_p95_ms": latency,
            "throughput_tiles_per_s": 1.0,
            "peak_rss_bytes": 2_000_000,
            "cost_per_km2_usd": 0.001,
            "label_accuracy": 0.25,
            "fp32_agreement": agreement,
            "accuracy_drop": 0.0,
        },
        "hardware": {"cpu_model": "test-cpu", "machine": "x86_64"},
    }
