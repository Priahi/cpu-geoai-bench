"""Global-average-pool classifier and 1×1 segmentation baseline."""

from __future__ import annotations

from typing import Any

import numpy as np

from cpu_geoai_bench.errors import BenchError, assert_never
from cpu_geoai_bench.export.recipe import Precision, recipe_for
from cpu_geoai_bench.models.weights import model_rng, xavier_uniform
from cpu_geoai_bench.quant import fake_quant, magnitude_prune, symmetric_scale
from cpu_geoai_bench.tasks import TaskSpec
from cpu_geoai_bench.tiles import validate_tiles


class NumpyBaseline:
    """A single linear readout on pooled pixels or on each pixel.

    Classification weight is ``(bands, classes)``. Segmentation weight is
    ``(classes, bands)``. INT8 snaps the input and the weight onto one scale
    each. Bias stays in float32.
    """

    supports_fp32_reference = True

    def __init__(self, task: TaskSpec, precision: Precision, prune_sparsity: float) -> None:
        self.name = "numpy-baseline"
        self.task = task
        self.precision: Precision = precision
        self.prune_sparsity = prune_sparsity
        rng = model_rng(self.name, task.name)
        if task.kind == "classification":
            shape = (task.bands, task.num_classes)
            fan_in, fan_out = task.bands, task.num_classes
        elif task.kind == "segmentation":
            shape = (task.num_classes, task.bands)
            fan_in, fan_out = task.bands, task.num_classes
        else:
            assert_never(task.kind)
        weight = xavier_uniform(rng, shape, fan_in, fan_out)
        if prune_sparsity:
            weight = magnitude_prune(weight, prune_sparsity)
        self.weight = weight
        self.bias = np.zeros((task.num_classes,), dtype=np.float32)
        self.weight_scale: float | None = None
        self.input_scale: float | None = None
        self._ready = precision == "fp32"

    def prepare(self, tiles: np.ndarray) -> None:
        batch = validate_tiles(tiles, self.task)
        if self.precision == "int8":
            self.weight_scale = symmetric_scale(self.weight)
            self.input_scale = symmetric_scale(batch)
        self._ready = True

    def predict(self, tiles: np.ndarray) -> np.ndarray:
        if not self._ready:
            raise BenchError("call prepare() before predict() on an int8 model")
        batch = validate_tiles(tiles, self.task)
        weight = self.weight
        if self.precision == "int8":
            if self.input_scale is None or self.weight_scale is None:
                raise BenchError("int8 baseline is missing scales")
            batch = fake_quant(batch, self.input_scale)
            weight = fake_quant(weight, self.weight_scale)
        if self.task.kind == "classification":
            pooled = batch.mean(axis=(2, 3), dtype=np.float32)
            logits = pooled @ weight + self.bias
            return np.ascontiguousarray(logits, dtype=np.float32)
        if self.task.kind == "segmentation":
            logits = np.einsum("nchw,kc->nkhw", batch, weight, optimize=True)
            logits = logits + self.bias.reshape(1, -1, 1, 1)
            return np.ascontiguousarray(logits, dtype=np.float32)
        assert_never(self.task.kind)

    def export_record(self) -> dict[str, Any]:
        weight_scales = {} if self.weight_scale is None else {"weight": self.weight_scale}
        activation_scales = {} if self.input_scale is None else {"input": self.input_scale}
        return {
            "recipe": recipe_for(self.precision),
            "precision": self.precision,
            "prune_sparsity": self.prune_sparsity,
            "bands": self.task.bands,
            "weight_scales": weight_scales,
            "activation_scales": activation_scales,
        }
