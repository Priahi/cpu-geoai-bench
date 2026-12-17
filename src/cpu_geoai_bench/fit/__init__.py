"""Workload-fit calculator for onboard power and downlink budgets."""

from cpu_geoai_bench.fit.calculator import (
    DEFAULT_ORBIT_DURATION_S,
    FitResult,
    fit_workload,
    format_fit,
)

__all__ = [
    "DEFAULT_ORBIT_DURATION_S",
    "FitResult",
    "fit_workload",
    "format_fit",
]
