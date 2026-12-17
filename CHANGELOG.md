# Changelog

## 0.1.0

First public release.

- Benchmark a user `.onnx` file on `.npy` or `.npz` chips, or on GeoTIFF chips with the optional `raster` extra.
- `--synthetic` runs the deterministic noise-tile microbenchmark. Built-in FP32 and INT8 models stay on that path.
- Report warmup count, p50, p95, and p99 latency, tiles per second, peak RSS, and an ONNX Runtime `intra_op_num_threads` sweep.
- Read Intel RAPL package energy from `/sys/class/powercap/intel-rapl` when that sysfs tree is readable. Otherwise the energy line is `N/A (RAPL unavailable)`.
- Publish to PyPI with Trusted Publishing on `v*` tags.
