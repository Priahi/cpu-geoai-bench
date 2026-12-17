"""Hardware fingerprint and optional Intel RAPL reads.

The fingerprint describes the CPU the run executed on. It does not record
hostname, username, or environment variables.
"""

from __future__ import annotations

import os
import platform
import resource
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from cpu_geoai_bench.errors import BenchError

FINGERPRINT_KEYS: tuple[str, ...] = (
    "schema_version",
    "system",
    "machine",
    "platform",
    "python",
    "cpu_model",
    "cpu_count_logical",
    "cpu_count_physical",
    "ram_bytes",
    "isa_flags",
    "numpy",
    "onnxruntime",
    "energy_counter",
)

_ISA_FLAGS: tuple[str, ...] = ("asimd", "avx", "avx2", "avx512f", "fma", "neon", "sse4_2")
_RAPL_ROOT = Path("/sys/class/powercap/intel-rapl")
RAPL_UNAVAILABLE_DISPLAY = "N/A (RAPL unavailable)"
_CPUINFO = Path("/proc/cpuinfo")
_MEMINFO = Path("/proc/meminfo")
_STATUS = Path("/proc/self/status")


def rapl_unavailable_note(root: Path = _RAPL_ROOT) -> str:
    """Explain a missing package-energy reading."""
    return (
        f"RAPL unavailable: {root} is missing or not readable. "
        "Energy is not estimated. Package counters need an Intel CPU and read permission "
        "on the powercap sysfs files."
    )


def energy_display(joules_per_tile: float | None, source: str) -> str:
    """Joules per tile, or the RAPL-unavailable marker."""
    if source != "intel-rapl" or joules_per_tile is None:
        return RAPL_UNAVAILABLE_DISPLAY
    return f"{joules_per_tile:.6f} J/tile"


def read_rapl_energy_uj(root: Path = _RAPL_ROOT) -> int | None:
    """Sum package-level RAPL energy counters in microjoules.

    Returns ``None`` when the sysfs tree is missing or unreadable. DRAM and
    other sub-domains are skipped so package energy is not double-counted.
    """
    if not root.is_dir():
        return None
    total = 0
    found = False
    try:
        domains = sorted(path for path in root.iterdir() if path.is_dir())
    except OSError:
        return None
    for domain in domains:
        name_path = domain / "name"
        energy_path = domain / "energy_uj"
        try:
            if not name_path.is_file() or not energy_path.is_file():
                continue
            name = name_path.read_text(encoding="utf-8").strip()
            if not name.startswith("package"):
                continue
            total += int(energy_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None
        found = True
    if not found:
        return None
    return total


def _proc_status_kb(field: str, status_path: Path = _STATUS) -> int | None:
    if not status_path.is_file():
        return None
    prefix = field + ":"
    try:
        lines = status_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith(prefix):
            parts = line.split()
            if len(parts) < 2:
                return None
            try:
                return int(parts[1])
            except ValueError:
                return None
    return None


def peak_rss_bytes() -> int:
    """Process resident-set high-water mark in bytes.

    On Linux this is ``VmHWM``. Elsewhere it falls back to ``ru_maxrss``
    (kilobytes on Linux, bytes on macOS). The mark covers the whole process,
    including interpreter and library startup.
    """
    hwm_kb = _proc_status_kb("VmHWM")
    if hwm_kb is not None:
        return hwm_kb * 1024
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def current_rss_bytes() -> int:
    """Current resident set in bytes, or the peak when current is unavailable."""
    rss_kb = _proc_status_kb("VmRSS")
    if rss_kb is not None:
        return rss_kb * 1024
    return peak_rss_bytes()


def _cpuinfo_text() -> str:
    if not _CPUINFO.is_file():
        return ""
    try:
        return _CPUINFO.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _cpu_model(cpuinfo: str) -> str:
    hardware = ""
    for stanza in cpuinfo.split("\n\n"):
        for line in stanza.splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            label = key.strip().lower()
            if label == "model name" and value.strip():
                return value.strip()
            if label == "hardware" and value.strip():
                hardware = value.strip()
    if hardware:
        return hardware
    processor = platform.processor().strip()
    if processor:
        return processor
    return "unknown"


def _physical_cores(cpuinfo: str) -> int | None:
    cores: set[tuple[str, str]] = set()
    for stanza in cpuinfo.split("\n\n"):
        info: dict[str, str] = {}
        for line in stanza.splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            info[key.strip().lower()] = value.strip()
        if "core id" in info and "physical id" in info:
            cores.add((info["physical id"], info["core id"]))
    if not cores:
        return None
    return len(cores)


def _isa_flags(cpuinfo: str) -> list[str]:
    found: set[str] = set()
    for line in cpuinfo.splitlines():
        lower = line.lower()
        if lower.startswith("flags") or lower.startswith("features"):
            if ":" not in line:
                continue
            tokens = set(line.split(":", 1)[1].split())
            found.update(flag for flag in _ISA_FLAGS if flag in tokens)
    return sorted(found)


def _ram_bytes() -> int | None:
    if not _MEMINFO.is_file():
        return None
    try:
        lines = _MEMINFO.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("MemTotal:"):
            parts = line.split()
            try:
                return int(parts[1]) * 1024
            except (IndexError, ValueError):
                return None
    return None


def fingerprint() -> dict[str, object]:
    """Capture a JSON-serializable description of this CPU."""
    cpuinfo = _cpuinfo_text()
    energy = read_rapl_energy_uj()
    logical = os.cpu_count()
    record: dict[str, object] = {
        "schema_version": 1,
        "system": platform.system(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": _cpu_model(cpuinfo),
        "cpu_count_logical": logical,
        "cpu_count_physical": _physical_cores(cpuinfo),
        "ram_bytes": _ram_bytes(),
        "isa_flags": _isa_flags(cpuinfo),
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "energy_counter": "intel-rapl" if energy is not None else "unavailable",
    }
    missing = [key for key in FINGERPRINT_KEYS if key not in record]
    if missing:
        raise BenchError(f"fingerprint missing keys: {', '.join(missing)}")
    return record
