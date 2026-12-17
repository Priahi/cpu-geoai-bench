"""Tiny U-Net: one 3×3 conv per level, two pool stages, skip concatenations.

Widths are 4 then 8 channels so a 64×64 tile stays cheap on a CPU. Height
and width must be divisible by 4. Classification reads out with a global
average pool and a linear layer; segmentation uses a 1×1 head.
"""

from __future__ import annotations

import numpy as np

from cpu_geoai_bench.errors import BenchError, assert_never
from cpu_geoai_bench.export.recipe import Precision
from cpu_geoai_bench.models.base import CalibratedNet
from cpu_geoai_bench.models.weights import model_rng
from cpu_geoai_bench.ops import conv2d_nchw, max_pool2d, relu, upsample_nearest
from cpu_geoai_bench.tasks import TaskSpec


class UnetSmall(CalibratedNet):
    """Encoder-decoder with skips. A U-Net variant, not a trained checkpoint."""

    def __init__(self, task: TaskSpec, precision: Precision, prune_sparsity: float) -> None:
        super().__init__("unet-small", task, precision, prune_sparsity)
        if task.height % 4 or task.width % 4:
            raise BenchError(
                f"unet-small needs height and width divisible by 4, got {task.height}x{task.width}"
            )
        rng = model_rng(self.name, task.name)
        bands = task.bands
        self._store(rng, "enc1", (4, bands, 3, 3), bands * 9, 4 * 9, 4)
        self._store(rng, "enc2", (8, 4, 3, 3), 4 * 9, 8 * 9, 8)
        self._store(rng, "bn", (8, 8, 3, 3), 8 * 9, 8 * 9, 8)
        self._store(rng, "dec1", (8, 16, 3, 3), 16 * 9, 8 * 9, 8)
        self._store(rng, "dec2", (4, 12, 3, 3), 12 * 9, 4 * 9, 4)
        if task.kind == "classification":
            self._store(rng, "head", (4, task.num_classes), 4, task.num_classes, task.num_classes)
        elif task.kind == "segmentation":
            self._store(rng, "head", (task.num_classes, 4, 1, 1), 4, task.num_classes, task.num_classes)
        else:
            assert_never(task.kind)

    def forward(
        self,
        tiles: np.ndarray,
        *,
        quantize_weights: bool,
        quantize_acts: bool,
        capture: dict[str, np.ndarray] | None,
    ) -> np.ndarray:
        values = self._activate("input", tiles, quantize_acts, capture)
        enc1 = relu(conv2d_nchw(values, self._weight("enc1", quantize_weights), self.biases["enc1"], padding=1))
        enc1 = self._activate("enc1", enc1, quantize_acts, capture)
        enc2 = relu(
            conv2d_nchw(
                max_pool2d(enc1),
                self._weight("enc2", quantize_weights),
                self.biases["enc2"],
                padding=1,
            )
        )
        enc2 = self._activate("enc2", enc2, quantize_acts, capture)
        bottleneck = relu(
            conv2d_nchw(
                max_pool2d(enc2),
                self._weight("bn", quantize_weights),
                self.biases["bn"],
                padding=1,
            )
        )
        bottleneck = self._activate("bn", bottleneck, quantize_acts, capture)
        merged_up = np.concatenate([upsample_nearest(bottleneck, 2), enc2], axis=1)
        dec1 = relu(conv2d_nchw(merged_up, self._weight("dec1", quantize_weights), self.biases["dec1"], padding=1))
        dec1 = self._activate("dec1", dec1, quantize_acts, capture)
        merged_full = np.concatenate([upsample_nearest(dec1, 2), enc1], axis=1)
        dec2 = relu(conv2d_nchw(merged_full, self._weight("dec2", quantize_weights), self.biases["dec2"], padding=1))
        dec2 = self._activate("dec2", dec2, quantize_acts, capture)
        if self.task.kind == "segmentation":
            return conv2d_nchw(dec2, self._weight("head", quantize_weights), self.biases["head"], padding=0)
        if self.task.kind == "classification":
            pooled = dec2.mean(axis=(2, 3), dtype=np.float32)
            return self._linear(pooled, "head", quantize_weights)
        assert_never(self.task.kind)
