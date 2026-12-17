"""Stable weight initialisation for structural baselines.

The stream is keyed by model and task name, not by the tile seed and not by
precision, so an INT8 run and its FP32 reference share weights.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np


def model_rng(model_name: str, task_name: str) -> np.random.Generator:
    """PCG64 generator keyed by a BLAKE2s digest of the model and task."""
    payload = f"{model_name}\0{task_name}".encode()
    digest = hashlib.blake2s(payload, digest_size=8).digest()
    seed = int.from_bytes(digest, "little") & 0xFFFFFFFF
    return np.random.default_rng(seed)


def xavier_uniform(rng: np.random.Generator, shape: tuple[int, ...], fan_in: int, fan_out: int) -> np.ndarray:
    """Xavier uniform float32 weights."""
    if fan_in < 1 or fan_out < 1:
        raise ValueError("fan_in and fan_out must be positive")
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=shape).astype(np.float32)
