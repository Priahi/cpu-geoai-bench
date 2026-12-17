"""Quantization, pruning, and convolution primitives."""

import numpy as np
import pytest

from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.ops import conv2d_nchw, depthwise_conv2d, max_pool2d, upsample_nearest
from cpu_geoai_bench.quant import fake_quant, magnitude_prune, quantize_int8, symmetric_scale


def test_half_even_and_saturation() -> None:
    assert int(quantize_int8(np.array([0.5], np.float32), 1.0)[0]) == 0
    assert int(quantize_int8(np.array([1.5], np.float32), 1.0)[0]) == 2
    assert int(quantize_int8(np.array([-1.5], np.float32), 1.0)[0]) == -2
    assert int(quantize_int8(np.array([200.0], np.float32), 1.0)[0]) == 127
    assert int(quantize_int8(np.array([-200.0], np.float32), 1.0)[0]) == -128


def test_fake_quant_lands_on_grid() -> None:
    scale = 0.25
    values = np.array([0.0, 0.2, 0.3, -0.4], np.float32)
    snapped = fake_quant(values, scale)
    assert snapped.tolist() == pytest.approx([0.0, 0.25, 0.25, -0.5])
    assert symmetric_scale(np.zeros(4, dtype=np.float32)) == 1.0
    assert symmetric_scale(np.array([127.0, -63.5], np.float32)) == pytest.approx(1.0)
    with pytest.raises(BenchError):
        fake_quant(values, 0.0)


def test_magnitude_prune_is_deterministic() -> None:
    weight = np.arange(10, dtype=np.float32)
    pruned = magnitude_prune(weight, 0.5)
    assert np.count_nonzero(pruned) == 5
    assert np.array_equal(pruned, magnitude_prune(weight, 0.5))
    assert np.array_equal(magnitude_prune(weight, 0.0), weight)
    with pytest.raises(BenchError):
        magnitude_prune(weight, 1.0)
    with pytest.raises(BenchError):
        magnitude_prune(weight, -0.1)


def test_conv_impulse_and_pool() -> None:
    values = np.zeros((1, 1, 3, 3), dtype=np.float32)
    values[0, 0, 1, 1] = 1.0
    kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    kernel[0, 0, 1, 1] = 2.0
    bias = np.zeros((1,), dtype=np.float32)
    output = conv2d_nchw(values, kernel, bias, padding=1)
    assert output.shape == (1, 1, 3, 3)
    assert output[0, 0, 1, 1] == pytest.approx(2.0)
    depth = depthwise_conv2d(values, kernel[0], bias, padding=1)
    assert depth[0, 0, 1, 1] == pytest.approx(2.0)
    pooled = max_pool2d(np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4), kernel=2)
    assert pooled.shape == (1, 1, 2, 2)
    assert pooled[0, 0, 0, 0] == pytest.approx(5.0)
    up = upsample_nearest(np.ones((1, 1, 1, 1), dtype=np.float32), 2)
    assert up.shape == (1, 1, 2, 2)
    assert float(up.sum()) == pytest.approx(4.0)
