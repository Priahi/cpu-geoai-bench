"""Small NCHW convolutions used by the NumPy baselines."""

from __future__ import annotations

import numpy as np

from cpu_geoai_bench.errors import BenchError


def relu(values: np.ndarray) -> np.ndarray:
    """Elementwise ReLU in float32."""
    return np.maximum(values, np.float32(0.0)).astype(np.float32, copy=False)


def conv2d_nchw(
    values: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None,
    *,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Cross-correlation. ``values`` is NCHW and ``weight`` is OIHW."""
    if stride < 1:
        raise BenchError("stride must be >= 1")
    if padding < 0:
        raise BenchError("padding must be >= 0")
    activations = np.ascontiguousarray(values, dtype=np.float32)
    kernels = np.ascontiguousarray(weight, dtype=np.float32)
    if activations.ndim != 4 or kernels.ndim != 4:
        raise BenchError("conv2d expects NCHW activations and OIHW weights")
    if padding:
        activations = np.pad(
            activations,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
        )
    _batch, channels, height, width = activations.shape
    out_channels, in_channels, kernel_h, kernel_w = kernels.shape
    if channels != in_channels:
        raise BenchError(f"conv channel mismatch: activations {channels}, weights {in_channels}")
    if kernel_h > height or kernel_w > width:
        raise BenchError("kernel is larger than the padded input")
    windows = np.lib.stride_tricks.sliding_window_view(
        activations, (kernel_h, kernel_w), axis=(2, 3)
    )
    if stride != 1:
        windows = windows[:, :, ::stride, ::stride, :, :]
    expected_h = (height - kernel_h) // stride + 1
    expected_w = (width - kernel_w) // stride + 1
    if windows.shape[2] != expected_h or windows.shape[3] != expected_w:
        raise BenchError("internal conv shape mismatch")
    output = np.einsum("nchwkl,ockl->nohw", windows, kernels, optimize=True)
    if bias is not None:
        output = output + np.ascontiguousarray(bias, dtype=np.float32).reshape(1, -1, 1, 1)
    return np.ascontiguousarray(output, dtype=np.float32)


def depthwise_conv2d(
    values: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None,
    *,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Depthwise cross-correlation. ``weight`` is ``(channels, kernel_h, kernel_w)``."""
    if stride < 1:
        raise BenchError("stride must be >= 1")
    if padding < 0:
        raise BenchError("padding must be >= 0")
    activations = np.ascontiguousarray(values, dtype=np.float32)
    kernels = np.ascontiguousarray(weight, dtype=np.float32)
    if activations.ndim != 4 or kernels.ndim != 3:
        raise BenchError("depthwise conv expects NCHW activations and (C, kh, kw) weights")
    if padding:
        activations = np.pad(
            activations,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
        )
    _batch, channels, height, width = activations.shape
    kernel_channels, kernel_h, kernel_w = kernels.shape
    if channels != kernel_channels:
        raise BenchError(
            f"depthwise channel mismatch: activations {channels}, weights {kernel_channels}"
        )
    if kernel_h > height or kernel_w > width:
        raise BenchError("kernel is larger than the padded input")
    windows = np.lib.stride_tricks.sliding_window_view(
        activations, (kernel_h, kernel_w), axis=(2, 3)
    )
    if stride != 1:
        windows = windows[:, :, ::stride, ::stride, :, :]
    output = np.einsum("nchwkl,ckl->nchw", windows, kernels, optimize=True)
    if bias is not None:
        output = output + np.ascontiguousarray(bias, dtype=np.float32).reshape(1, -1, 1, 1)
    return np.ascontiguousarray(output, dtype=np.float32)


def max_pool2d(values: np.ndarray, kernel: int = 2) -> np.ndarray:
    """Non-overlapping max pool. Spatial size must divide ``kernel``."""
    if kernel < 1:
        raise BenchError("pool kernel must be >= 1")
    activations = np.ascontiguousarray(values, dtype=np.float32)
    _batch, _channels, height, width = activations.shape
    if height % kernel or width % kernel:
        raise BenchError(f"spatial size {height}x{width} is not divisible by pool {kernel}")
    windows = np.lib.stride_tricks.sliding_window_view(
        activations, (kernel, kernel), axis=(2, 3)
    )
    pooled = windows[:, :, ::kernel, ::kernel, :, :].max(axis=(-1, -2))
    return np.ascontiguousarray(pooled, dtype=np.float32)


def upsample_nearest(values: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbour upsample along height and width."""
    if factor < 1:
        raise BenchError("upsample factor must be >= 1")
    activations = np.ascontiguousarray(values, dtype=np.float32)
    if factor == 1:
        return activations
    upsampled = np.repeat(np.repeat(activations, factor, axis=2), factor, axis=3)
    return np.ascontiguousarray(upsampled, dtype=np.float32)
