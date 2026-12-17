"""Shared prepare/predict contract and INT8 calibration for multi-layer nets."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from cpu_geoai_bench.errors import BenchError
from cpu_geoai_bench.export.recipe import Precision, recipe_for
from cpu_geoai_bench.models.weights import xavier_uniform
from cpu_geoai_bench.quant import fake_quant, magnitude_prune, symmetric_scale
from cpu_geoai_bench.tasks import TaskSpec
from cpu_geoai_bench.tiles import validate_tiles


class InferenceModel(Protocol):
    """A CPU model that scores one NCHW batch."""

    name: str
    precision: Precision
    supports_fp32_reference: bool

    def prepare(self, tiles: np.ndarray) -> None:
        """Calibrate INT8 scales. FP32 implementations may no-op."""

    def predict(self, tiles: np.ndarray) -> np.ndarray:
        """Return logits. Classification is ``(N, K)``; segmentation is ``(N, K, H, W)``."""

    def export_record(self) -> dict[str, Any]:
        """Recipe name, band count, and the scales used for this precision."""


class CalibratedNet:
    """Multi-layer net with optional symmetric per-tensor INT8 fake-quant."""

    name: str
    precision: Precision
    supports_fp32_reference: bool = True

    def __init__(
        self,
        name: str,
        task: TaskSpec,
        precision: Precision,
        prune_sparsity: float,
    ) -> None:
        self.name = name
        self.task = task
        self.precision = precision
        self.prune_sparsity = prune_sparsity
        self.weights: dict[str, np.ndarray] = {}
        self.biases: dict[str, np.ndarray] = {}
        self.weight_scales: dict[str, float] | None = None
        self.act_scales: dict[str, float] | None = None
        self._ready = precision == "fp32"

    def _store(
        self,
        rng: np.random.Generator,
        name: str,
        shape: tuple[int, ...],
        fan_in: int,
        fan_out: int,
        bias_len: int,
    ) -> None:
        weight = xavier_uniform(rng, shape, fan_in, fan_out)
        if self.prune_sparsity:
            weight = magnitude_prune(weight, self.prune_sparsity)
        self.weights[name] = weight
        self.biases[name] = np.zeros((bias_len,), dtype=np.float32)

    def prepare(self, tiles: np.ndarray) -> None:
        batch = validate_tiles(tiles, self.task)
        if self.precision == "fp32":
            self._ready = True
            return
        self.weight_scales = {key: symmetric_scale(value) for key, value in self.weights.items()}
        capture: dict[str, np.ndarray] = {}
        self.forward(batch, quantize_weights=True, quantize_acts=False, capture=capture)
        self.act_scales = {key: symmetric_scale(value) for key, value in capture.items()}
        self._ready = True

    def predict(self, tiles: np.ndarray) -> np.ndarray:
        if not self._ready:
            raise BenchError("call prepare() before predict() on an int8 model")
        batch = validate_tiles(tiles, self.task)
        quantize = self.precision == "int8"
        return self.forward(batch, quantize_weights=quantize, quantize_acts=quantize, capture=None)

    def forward(
        self,
        tiles: np.ndarray,
        *,
        quantize_weights: bool,
        quantize_acts: bool,
        capture: dict[str, np.ndarray] | None,
    ) -> np.ndarray:
        """Subclasses implement the network."""
        raise NotImplementedError

    def _weight(self, name: str, quantize_weights: bool) -> np.ndarray:
        weight = self.weights[name]
        if not quantize_weights:
            return weight
        if self.weight_scales is None:
            raise BenchError("int8 weights have no scale; call prepare()")
        return fake_quant(weight, self.weight_scales[name])

    def _activate(
        self,
        name: str,
        tensor: np.ndarray,
        quantize_acts: bool,
        capture: dict[str, np.ndarray] | None,
    ) -> np.ndarray:
        if capture is not None:
            capture[name] = tensor
        if not quantize_acts:
            return tensor
        if self.act_scales is None or name not in self.act_scales:
            raise BenchError(f"missing activation scale for {name!r}; call prepare()")
        return fake_quant(tensor, self.act_scales[name])

    def _linear(self, features: np.ndarray, name: str, quantize_weights: bool) -> np.ndarray:
        weight = self._weight(name, quantize_weights)
        return np.ascontiguousarray(features @ weight + self.biases[name], dtype=np.float32)

    def export_record(self) -> dict[str, Any]:
        return {
            "recipe": recipe_for(self.precision),
            "precision": self.precision,
            "prune_sparsity": self.prune_sparsity,
            "bands": self.task.bands,
            "weight_scales": {} if self.weight_scales is None else dict(self.weight_scales),
            "activation_scales": {} if self.act_scales is None else dict(self.act_scales),
        }
