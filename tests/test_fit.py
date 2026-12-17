"""Orbit fit calculator."""

import pytest

from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.fit.calculator import fit_workload, format_fit


def test_spec_example_fits_a_15w_budget() -> None:
    result = fit_workload(400, 0.8, 15.0)
    assert result.energy_per_orbit_j == pytest.approx(320.0)
    assert result.energy_budget_j == pytest.approx(81_000.0)
    assert result.inference_time_s == pytest.approx(320.0 / 15.0)
    assert result.duty_cycle == pytest.approx(320.0 / (15.0 * 5400.0))
    assert result.average_power_w == pytest.approx(320.0 / 5400.0)
    assert result.fits is True
    assert result.max_tiles_in_budget == 101_250
    text = format_fit(result)
    assert "fits: true" in text
    assert "max_tiles_in_budget: 101250" in text
    assert "duty_cycle: 0.003951" in text


def test_over_budget_and_downlink() -> None:
    result = fit_workload(
        1_000_000,
        1.0,
        1.0,
        orbit_duration_s=10.0,
        raw_bytes_per_tile=1000.0,
        product_bytes_per_tile=100.0,
    )
    assert result.fits is False
    assert result.max_tiles_in_budget == 10
    assert result.downlink_saved_bytes == pytest.approx(900_000_000.0)
    assert result.downlink_saved_ratio == pytest.approx(0.9)


def test_zero_joules_is_unbounded_and_validation_fails_closed() -> None:
    result = fit_workload(10, 0.0, 5.0, orbit_duration_s=100.0)
    assert result.fits is True
    assert result.max_tiles_in_budget is None
    assert "unbounded" in format_fit(result)
    with pytest.raises(BenchError):
        fit_workload(1, 1.0, 0.0)
    with pytest.raises(BenchError):
        fit_workload(-1, 1.0, 1.0)
    with pytest.raises(BenchError):
        fit_workload(1, 1.0, 1.0, raw_bytes_per_tile=10.0)
    with pytest.raises(BenchError):
        fit_workload(1, -0.1, 1.0)
