"""Fingerprint and RAPL parsing."""

import json
from pathlib import Path

from cpu_geoai_bench.hardware import (
    FINGERPRINT_KEYS,
    current_rss_bytes,
    fingerprint,
    peak_rss_bytes,
    read_rapl_energy_uj,
)


def test_fingerprint_schema_has_no_host_identity() -> None:
    record = fingerprint()
    assert tuple(record) == FINGERPRINT_KEYS
    assert "hostname" not in record
    assert "user" not in record
    assert record["machine"]
    assert record["numpy"]
    assert record["onnxruntime"]
    assert record["energy_counter"] in {"intel-rapl", "unavailable"}
    json.dumps(record)
    assert peak_rss_bytes() > 1_000_000
    assert current_rss_bytes() > 0


def test_rapl_reads_package_domains_only(tmp_path: Path) -> None:
    package = tmp_path / "intel-rapl:0"
    package.mkdir()
    (package / "name").write_text("package-0\n", encoding="utf-8")
    (package / "energy_uj").write_text("1000\n", encoding="utf-8")
    dram = package / "intel-rapl:0:0"
    dram.mkdir()
    (dram / "name").write_text("dram\n", encoding="utf-8")
    (dram / "energy_uj").write_text("50\n", encoding="utf-8")
    assert read_rapl_energy_uj(tmp_path) == 1000

    other = tmp_path / "intel-rapl:1"
    other.mkdir()
    (other / "name").write_text("psys\n", encoding="utf-8")
    (other / "energy_uj").write_text("9\n", encoding="utf-8")
    assert read_rapl_energy_uj(tmp_path) == 1000
    assert read_rapl_energy_uj(tmp_path / "missing") is None
