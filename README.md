# cpu-geoai-bench

Reproducible CPU inference benchmarks for Earth observation models exported to ONNX, including INT8 graphs.

The tool times a model on your satellite chips, or on a deterministic noise-tile microbenchmark. It reports warmup count, latency percentiles, tiles per second, peak resident memory, an ONNX Runtime thread sweep, and Intel RAPL package energy when the sysfs counter is readable.

Parsa Riahi, Toronto. Write-ups: https://parsariahi.com

Source: https://github.com/Priahi/cpu-geoai-bench

## Install

Python 3.11, 3.12, or 3.13.

```bash
python -m pip install cpu-geoai-bench
```

GeoTIFF chips need the raster extra:

```bash
python -m pip install "cpu-geoai-bench[raster]"
```

From a checkout:

```bash
python -m pip install -e ".[dev]"
```

Runtime dependencies are NumPy, ONNX, and ONNX Runtime. Inference is CPU only.

## Benchmark your ONNX model

`--chips` is a `.npy` file, a `.npz` file, or a directory of those files. With the raster extra, the directory may hold `.tif` and `.tiff` chips. Values are cast to float32. They are not rescaled unless you pass `--scale` (for example `255` or `10000`).

A directory is stacked in filename order. `labels.npy` in that directory is optional class labels, not another chip. A single `.npz` may store labels under `labels` or `y`.

`--threads` sets ONNX Runtime `intra_op_num_threads`. A comma-separated list runs the same workload once per count. `inter_op_num_threads` stays 1.

```bash
cgb run --onnx model.onnx --chips ./chips --warmup 5 --repeats 30 --threads 1,2,4 --gsd-m 10
```

`--gsd-m` is metres per pixel. It is used only for tile area and the cost column. Omit it and those fields stay empty.

```python
from cpu_geoai_bench import benchmark

report = benchmark(
    onnx="model.onnx",
    chips="chips",
    warmup=5,
    repeats=30,
    threads=(1, 2, 4),
    gsd_m=10.0,
)
print(report["runs"][0]["metrics"]["latency_p50_ms"])
```

One thread count returns a single result object. Several thread counts return `{"kind": "thread_sweep", "runs": [...]}`.

Chip arrays are NCHW after loading. `--layout chw`, `hwc`, `nchw`, or `nhwc` overrides the automatic channel axis. `--model-layout` overrides the ONNX input layout when the graph does not make the channel axis obvious. The default model layout for a fully dynamic rank-4 input is NCHW.

## Synthetic microbenchmark

`--synthetic` builds deterministic noise tiles for a named task. It does not read imagery. `eurosat-rgb` is 64 by 64, 3 bands, 10 classes, 10 m pixels. Those are the public EuroSAT dimensions. The pixels are not EuroSAT images. `eurosat-ms` is the 13-band shape. `sen2-seg` is a 64 by 64, 4-band segmentation shape at 10 m. `smoke-cls` and `smoke-seg` are 16 by 16 tasks for a short check.

Built-in models are untrained structural baselines: a NumPy linear readout, a tiny U-Net, a depthwise-separable stack, and an ONNX Runtime export of the linear readout. Label accuracy on this path is an argmax match against the synthetic labels. It is not a score on a labelled archive.

```bash
cgb tasks
cgb run --synthetic --task eurosat-rgb --model onnx-baseline --precision int8 --device cpu
cgb run --synthetic --onnx model.onnx --task eurosat-rgb --repeats 20 --threads 1,2
cgb run --synthetic --task smoke-cls --model numpy-baseline --precision fp32 --device cpu --repeats 2 --warmup 1
```

```python
from cpu_geoai_bench import benchmark

benchmark(model="onnx-baseline", synthetic=True, task="eurosat-rgb", precision="int8")
benchmark(onnx="model.onnx", synthetic=True, task="eurosat-rgb", repeats=20, threads=(1, 2))
```

`--precision int8` on a built-in model runs the symmetric per-tensor fake-quant recipe. On a user `.onnx` file, `--precision` is only a label stored in the result. The file is not rewritten. Omit it and the recorded precision is `external`.

## Sample output

These two transcripts are from one smoke run on a 4-vCPU Intel Xeon where `/sys/class/powercap/intel-rapl` was not readable. They are not a performance target. A different CPU, model, or chip size will produce different numbers.

User ONNX file, two 16 by 16 by 3 `.npy` chips, `--threads 1,2`:

```text
input: chips
model: tiny.onnx
precision: external
warmup: 1
repeats: 2
chip_count: 2
threads  p50_ms    p95_ms    p99_ms    tiles/s   peak_mib  energy
1       0.0218    0.0293    0.0300    45912.628 77.61     N/A (RAPL unavailable)
2       0.0160    0.0192    0.0195    62315.002 77.76     N/A (RAPL unavailable)
note: RAPL unavailable: /sys/class/powercap/intel-rapl is missing or not readable. Energy is not estimated. Package counters need an Intel CPU and read permission on the powercap sysfs files.
```

Synthetic microbenchmark, `smoke-cls`, `numpy-baseline`, FP32:

```text
input: synthetic
task: smoke-cls
model: numpy-baseline
precision: fp32
device: cpu
threads: 1
warmup: 1
repeats: 2
latency_p50_ms: 0.020473
latency_p95_ms: 0.026817
latency_p99_ms: 0.027381
throughput_tiles_per_s: 48846.012916
peak_rss_bytes: 74477568
energy: N/A (RAPL unavailable)
```

`cgb report a.json b.json` prints a Markdown table of those rows and a latency Pareto set. Rows without a paired FP32 agreement stay off the frontier. `--svg` writes a scatter plot with no extra plotting dependency.

## Metrics

| Metric | Definition |
| --- | --- |
| Warmup | `predict` calls before timing. They are outside the latency samples and outside the RAPL window. |
| Latency p50 / p95 / p99 | Per-tile wall time. Batch wall time is divided by the batch size. The percentile is linear. |
| Throughput | `1000 / mean(per-tile latency in ms)` tiles per second. |
| Peak RSS | Process resident-set high-water mark (`VmHWM` on Linux), in bytes. This includes interpreter and library startup. A thread sweep does not reset the mark, so later rows can only stay the same or rise. |
| Thread sweep | One ONNX Runtime session per `intra_op_num_threads` value. |
| Cost per km2 | `((p50_ms / 1000) / 3600) * usd_per_cpu_hour / tile_area_km2`. Tile area is `(height * gsd_m) * (width * gsd_m) / 1e6`. |
| Label accuracy | Argmax match against synthetic labels, or against labels loaded with the chips. Null when there are no labels or the output is not class logits. |
| FP32 agreement | Share of argmax decisions that match the FP32 twin of a built-in INT8 model. Null for a user ONNX file. |
| Energy | Intel RAPL package energy across the timed repeats, in joules per tile, when `/sys/class/powercap/intel-rapl` is readable. Otherwise the text report says `N/A (RAPL unavailable)` and the JSON energy numbers are null. |

The default `--usd-per-cpu-hour` is `0.04`. That is a placeholder so the cost column can be filled. Pass the rate you pay.

A 64 by 64 tile at 10 m covers 0.4096 km2. Real tiles take milliseconds, so the reported cost is much smaller than one CPU-hour.

Repeats re-run batches drawn from the loaded chips. The batch size stays fixed. A remainder that does not fill a batch is dropped and named in the notes. Warmup uses the same batches and is not scored.

## Workload fit

`cgb fit` answers whether one orbit of tiles fits a continuous power budget, and how much raw downlink a smaller product would avoid.

```bash
cgb fit --tiles-per-orbit 400 --joules-per-tile 0.8 --power-budget-w 15
```

```text
tiles_per_orbit: 400
joules_per_tile: 0.800000
power_budget_w: 15.000000
orbit_duration_s: 5400.000000
energy_per_orbit_j: 320.000000
energy_budget_j: 81000.000000
average_power_w: 0.059259
inference_time_s: 21.333333
duty_cycle: 0.003951
fits: true
max_tiles_in_budget: 101250
downlink_saved_bytes: null
downlink_saved_ratio: null
```

The default orbit is 5400 s, a 90-minute low-Earth-orbit approximation. Replace it with `--orbit-s`. Duty cycle is the fraction of that orbit the computer must run at `power_budget_w` to spend `tiles * joules` of energy. Pass `--raw-bytes-per-tile` and `--product-bytes-per-tile` together to record bytes not downlinked.

Joules can come from a RAPL run (`energy_joules_per_tile` in the result JSON) or from an external meter. Machines without a readable RAPL counter should use the external measurement.

## INT8 export

For built-in models, FP32 is the reference recipe. INT8 is symmetric per-tensor fake-quantization onto int8 codes `[-128, 127]` with zero point 0. The scale is the max absolute value divided by 127. Round-half goes to even. The ONNX baseline stores the weight as an int8 initializer and dequantizes it in the graph. Biases stay in float32. `--prune` drops the smallest-magnitude fraction of each weight before the scale is chosen.

Activation scales for the U-Net and the depthwise stack are measured on the timed batch with weights already fake-quantized.

## Adding a device

Run `cgb hardware` and a `cgb run ... --json-out` on the machine. The JSON records the CPU model, ISA flags, logical and physical core counts, RAM, NumPy and ONNX Runtime versions, and whether RAPL was readable. It does not record a hostname. Send that file with the command line and the board name. Do not commit imagery or weights unless the licence allows redistribution.

## Adding a model

Register a name in `cpu_geoai_bench.models.registry`. The object needs `prepare(tiles)`, `predict(tiles)`, and `export_record()`. `predict` returns logits shaped `(N, classes)` or `(N, classes, H, W)`. Set `supports_fp32_reference` when an FP32 twin with the same weights exists, so INT8 runs can report agreement. Weight initialisers should depend on the model and task name, not on the tile seed or the precision.

An existing ONNX graph is timed with `--onnx model.onnx` and either `--chips` or `--synthetic --task`.

## Comparison report

`cgb report` prints a Markdown table of threads, latency, throughput, peak RSS, USD/km2, label accuracy, and FP32 agreement. The Pareto section keeps rows that are not beaten on both higher agreement and lower p50 latency. Identical points both stay. `--svg` writes a scatter plot. `--json` prints the same rows and the frontier. A thread-sweep JSON file is expanded into one row per thread count.

## Limitations

- `--synthetic` tiles are noise. Label accuracy there is not a EuroSAT or land-cover leaderboard number.
- Built-in INT8 is a fake-quant recipe inside the timed loop. It is not a vendor INT8 kernel measurement (oneDNN, VNNI, or a NEON dot-product).
- A user ONNX file is executed as provided. This package does not quantize it.
- Peak RSS is the process high-water mark.
- The CLI sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` to 1 when those variables are unset, and it does so before NumPy loads. The Python API does the same on import. A pool that is already initialized is unchanged. `--threads` does not resize that pool. It sets ONNX Runtime `intra_op_num_threads`.
- ONNX Runtime sessions use basic graph optimizations. Extended fusions can rewrite the built-in INT8 rounding grid, so they are left off.
- RAPL package energy includes whatever else runs on that package during the timed repeats. Warmup is outside that window. A counter that is missing, unreadable, or wraps is reported as `N/A (RAPL unavailable)`. Energy is not estimated in that case.
- The cost rate is an input. The fit calculator does not model solar generation, battery state, or a radio schedule beyond the joules, power, orbit length, and optional byte sizes you pass.
- There is no GPU or NPU path. `--device` must be `cpu`.
- Chip values are not normalized. Pass `--scale` when the model expects a specific range.
- GeoTIFF reads need `cpu-geoai-bench[raster]`.

## Licence

Apache-2.0. See `LICENSE`.
