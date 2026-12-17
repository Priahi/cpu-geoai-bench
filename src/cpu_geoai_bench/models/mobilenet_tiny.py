"""MobileNet-class stack: a 3×3 stem plus three depthwise-separable blocks.

Spatial size is preserved so the segmentation head stays aligned with the
tile. That keeps the baseline comparable across tasks; it is not a width
or resolution search.
"""

from __future__ import annotations

import numpy as np

from cpu_geoai_bench.errors import assert_never
from cpu_geoai_bench.export.recipe import Precision
from cpu_geoai_bench.models.base import CalibratedNet
from cpu_geoai_bench.models.weights import model_rng
from cpu_geoai_bench.ops import conv2d_nchw, depthwise_conv2d, relu
from cpu_geoai_bench.tasks import TaskSpec


class MobileNetTiny(CalibratedNet):
    """Depthwise-separable classifier / segmenter with untrained weights."""

    def __init__(self, task: TaskSpec, precision: Precision, prune_sparsity: float) -> None:
        super().__init__("mobilenet-tiny", task, precision, prune_sparsity)
        rng = model_rng(self.name, task.name)
        bands = task.bands
        self._store(rng, "stem", (8, bands, 3, 3), bands * 9, 8 * 9, 8)
        self._store(rng, "dw1", (8, 3, 3), 9, 9, 8)
        self._store(rng, "pw1", (12, 8, 1, 1), 8, 12, 12)
        self._store(rng, "dw2", (12, 3, 3), 9, 9, 12)
        self._store(rng, "pw2", (16, 12, 1, 1), 12, 16, 16)
        self._store(rng, "dw3", (16, 3, 3), 9, 9, 16)
        self._store(rng, "pw3", (16, 16, 1, 1), 16, 16, 16)
        if task.kind == "classification":
            self._store(rng, "head", (16, task.num_classes), 16, task.num_classes, task.num_classes)
        elif task.kind == "segmentation":
            self._store(rng, "head", (task.num_classes, 16, 1, 1), 16, task.num_classes, task.num_classes)
        else:
            assert_never(task.kind)

    def _dw_pw(
        self,
        values: np.ndarray,
        dw_name: str,
        pw_name: str,
        quantize_weights: bool,
        quantize_acts: bool,
        capture: dict[str, np.ndarray] | None,
    ) -> np.ndarray:
        depthwise = relu(
            depthwise_conv2d(
                values,
                self._weight(dw_name, quantize_weights),
                self.biases[dw_name],
                padding=1,
            )
        )
        depthwise = self._activate(dw_name, depthwise, quantize_acts, capture)
        pointwise = relu(
            conv2d_nchw(
                depthwise,
                self._weight(pw_name, quantize_weights),
                self.biases[pw_name],
                padding=0,
            )
        )
        return self._activate(pw_name, pointwise, quantize_acts, capture)

    def forward(
        self,
        tiles: np.ndarray,
        *,
        quantize_weights: bool,
        quantize_acts: bool,
        capture: dict[str, np.ndarray] | None,
    ) -> np.ndarray:
        values = self._activate("input", tiles, quantize_acts, capture)
        stem = relu(conv2d_nchw(values, self._weight("stem", quantize_weights), self.biases["stem"], padding=1))
        stem = self._activate("stem", stem, quantize_acts, capture)
        hidden = self._dw_pw(stem, "dw1", "pw1", quantize_weights, quantize_acts, capture)
        hidden = self._dw_pw(hidden, "dw2", "pw2", quantize_weights, quantize_acts, capture)
        hidden = self._dw_pw(hidden, "dw3", "pw3", quantize_weights, quantize_acts, capture)
        if self.task.kind == "segmentation":
            return conv2d_nchw(hidden, self._weight("head", quantize_weights), self.biases["head"], padding=0)
        if self.task.kind == "classification":
            pooled = hidden.mean(axis=(2, 3), dtype=np.float32)
            return self._linear(pooled, "head", quantize_weights)
        assert_never(self.task.kind)
