"""Symmetric per-tensor int8 fake-quantization.

Weights and activations are snapped onto the int8 code range [-128, 127]
with a shared zero point of 0. The scale is max-abs divided by 127, so a
calibrated extreme lands on ±127 and the extra negative code is only used
when a later value exceeds the calibration range. This is the numerical
recipe behind the ONNX baseline export, not a vendor integer kernel.
"""

from __future__ import annotations

import math

import numpy as np

from cpu_geoai_bench.errors import BenchError

QMIN = -128
QMAX = 127


def symmetric_scale(values: np.ndarray) -> float:
    """Per-tensor scale that maps the max absolute value to 127."""
    if values.size == 0:
        return 1.0
    max_abs = float(np.max(np.abs(values)))
    if not math.isfinite(max_abs):
        raise BenchError("cannot quantize non-finite values")
    if max_abs == 0.0:
        return 1.0
    return max_abs / 127.0


def quantize_int8(values: np.ndarray, scale: float) -> np.ndarray:
    """Round to the nearest int8 code using round-half-to-even."""
    if scale <= 0.0 or not math.isfinite(scale):
        raise BenchError("quantization scale must be a positive finite number")
    scale32 = np.float32(scale)
    codes = np.rint(np.asarray(values, dtype=np.float32) / scale32)
    codes = np.clip(codes, QMIN, QMAX)
    return codes.astype(np.int8)


def fake_quant(values: np.ndarray, scale: float) -> np.ndarray:
    """Quantize and dequantize. Output sits on the int8 grid in float32."""
    codes = quantize_int8(values, scale).astype(np.float32)
    return codes * np.float32(scale)


def magnitude_prune(weight: np.ndarray, sparsity: float) -> np.ndarray:
    """Zero the smallest-magnitude fraction of a tensor.

    `sparsity` is in ``[0, 1)``. Ties break by index so the mask is stable.
    """
    if sparsity < 0.0 or sparsity >= 1.0 or not math.isfinite(sparsity):
        raise BenchError("prune sparsity must be in [0, 1)")
    array = np.asarray(weight)
    if sparsity == 0.0 or array.size == 0:
        return array.copy()
    count = int(math.floor(sparsity * array.size))
    if count <= 0:
        return array.copy()
    flat = array.reshape(-1)
    order = np.argsort(np.abs(flat), kind="mergesort")
    pruned = flat.copy()
    pruned[order[:count]] = 0
    return pruned.reshape(array.shape)
