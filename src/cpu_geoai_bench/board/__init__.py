"""Comparison tables and Pareto plots."""

from cpu_geoai_bench.board.compare import nondominated, pareto_latency, render_markdown
from cpu_geoai_bench.board.plot import render_svg

__all__ = ["nondominated", "pareto_latency", "render_markdown", "render_svg"]
