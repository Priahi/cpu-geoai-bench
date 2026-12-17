"""Orbit workload fit: energy, duty cycle, and downlink saved.

``duty_cycle`` is the fraction of the orbit the payload must run at
``power_budget_w`` to process ``tiles_per_orbit``. The default orbit length
is 5400 s, a public 90-minute low-Earth-orbit approximation. Replace it with
the mission period.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from cpu_geoai_bench.errors import BenchError

DEFAULT_ORBIT_DURATION_S = 5400.0


@dataclass(frozen=True)
class FitResult:
    """Whether one orbit of tiles fits a continuous power budget."""

    tiles_per_orbit: int
    joules_per_tile: float
    power_budget_w: float
    orbit_duration_s: float
    raw_bytes_per_tile: float | None
    product_bytes_per_tile: float | None
    energy_per_orbit_j: float
    energy_budget_j: float
    average_power_w: float
    inference_time_s: float
    duty_cycle: float
    fits: bool
    max_tiles_in_budget: int | None
    downlink_saved_bytes: float | None
    downlink_saved_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise BenchError(f"{name} must be finite")
    return value


def _fits(used: float, budget: float) -> bool:
    return used <= budget or math.isclose(used, budget, rel_tol=1e-12, abs_tol=1e-9)


def _largest_tile_count(energy_budget_j: float, joules_per_tile: float) -> int:
    """Largest tile count whose energy is within budget, allowing an ulp of slack."""
    estimate = energy_budget_j / joules_per_tile
    count = max(0, int(math.floor(estimate)))

    def tile_fits(tiles: int) -> bool:
        return _fits(tiles * joules_per_tile, energy_budget_j)

    while tile_fits(count + 1):
        count += 1
    while count > 0 and not tile_fits(count):
        count -= 1
    return count


def fit_workload(
    tiles_per_orbit: int,
    joules_per_tile: float,
    power_budget_w: float,
    *,
    orbit_duration_s: float = DEFAULT_ORBIT_DURATION_S,
    raw_bytes_per_tile: float | None = None,
    product_bytes_per_tile: float | None = None,
) -> FitResult:
    """Compute energy, duty cycle, feasible tile count, and downlink savings."""
    if isinstance(tiles_per_orbit, bool) or not isinstance(tiles_per_orbit, int):
        raise BenchError("tiles_per_orbit must be an integer")
    if tiles_per_orbit < 0:
        raise BenchError("tiles_per_orbit must be >= 0")
    joules = _require_finite("joules_per_tile", float(joules_per_tile))
    power = _require_finite("power_budget_w", float(power_budget_w))
    orbit = _require_finite("orbit_duration_s", float(orbit_duration_s))
    if joules < 0.0:
        raise BenchError("joules_per_tile must be >= 0")
    if power <= 0.0:
        raise BenchError("power_budget_w must be > 0")
    if orbit <= 0.0:
        raise BenchError("orbit_duration_s must be > 0")
    if (raw_bytes_per_tile is None) ^ (product_bytes_per_tile is None):
        raise BenchError(
            "downlink savings need both raw_bytes_per_tile and product_bytes_per_tile"
        )
    raw = None if raw_bytes_per_tile is None else _require_finite("raw_bytes_per_tile", float(raw_bytes_per_tile))
    product = (
        None
        if product_bytes_per_tile is None
        else _require_finite("product_bytes_per_tile", float(product_bytes_per_tile))
    )
    if raw is not None and raw < 0.0:
        raise BenchError("raw_bytes_per_tile must be >= 0")
    if product is not None and product < 0.0:
        raise BenchError("product_bytes_per_tile must be >= 0")

    energy_per_orbit = tiles_per_orbit * joules
    energy_budget = power * orbit
    saved: float | None
    ratio: float | None
    if raw is None or product is None:
        saved = None
        ratio = None
    else:
        saved = tiles_per_orbit * (raw - product)
        ratio = None if raw == 0.0 else (raw - product) / raw
    max_tiles: int | None
    if joules == 0.0:
        max_tiles = None
    else:
        max_tiles = _largest_tile_count(energy_budget, joules)
    return FitResult(
        tiles_per_orbit=tiles_per_orbit,
        joules_per_tile=joules,
        power_budget_w=power,
        orbit_duration_s=orbit,
        raw_bytes_per_tile=raw,
        product_bytes_per_tile=product,
        energy_per_orbit_j=energy_per_orbit,
        energy_budget_j=energy_budget,
        average_power_w=energy_per_orbit / orbit,
        inference_time_s=energy_per_orbit / power,
        duty_cycle=(energy_per_orbit / power) / orbit,
        fits=_fits(energy_per_orbit, energy_budget),
        max_tiles_in_budget=max_tiles,
        downlink_saved_bytes=saved,
        downlink_saved_ratio=ratio,
    )


def format_fit(result: FitResult) -> str:
    """Stable key/value block for the fit command."""

    def num(value: float | None) -> str:
        if value is None:
            return "null"
        return f"{value:.6f}"

    max_tiles = "unbounded" if result.max_tiles_in_budget is None else str(result.max_tiles_in_budget)
    lines = [
        f"tiles_per_orbit: {result.tiles_per_orbit}",
        f"joules_per_tile: {result.joules_per_tile:.6f}",
        f"power_budget_w: {result.power_budget_w:.6f}",
        f"orbit_duration_s: {result.orbit_duration_s:.6f}",
        f"energy_per_orbit_j: {result.energy_per_orbit_j:.6f}",
        f"energy_budget_j: {result.energy_budget_j:.6f}",
        f"average_power_w: {result.average_power_w:.6f}",
        f"inference_time_s: {result.inference_time_s:.6f}",
        f"duty_cycle: {result.duty_cycle:.6f}",
        f"fits: {'true' if result.fits else 'false'}",
        f"max_tiles_in_budget: {max_tiles}",
        f"downlink_saved_bytes: {num(result.downlink_saved_bytes)}",
        f"downlink_saved_ratio: {num(result.downlink_saved_ratio)}",
    ]
    return "\n".join(lines) + "\n"
