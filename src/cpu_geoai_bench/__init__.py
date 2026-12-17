"""CPU inference benchmarks for Earth observation ONNX models."""

from __future__ import annotations

import os

# Pin BLAS pools before NumPy loads. setdefault keeps an explicit override.
# A pool that is already initialized is left as the process started it.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

__version__ = "0.1.0"

from cpu_geoai_bench.bench import benchmark  # noqa: E402

__all__ = ["__version__", "benchmark"]
