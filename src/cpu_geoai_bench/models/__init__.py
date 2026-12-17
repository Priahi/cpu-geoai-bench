"""NumPy and ONNX CPU model adapters."""

from cpu_geoai_bench.models.registry import MODEL_NAMES, build_model, parse_model_name

__all__ = ["MODEL_NAMES", "build_model", "parse_model_name"]
