# Contributing

## Hardware rows

1. Install the package on the machine you are measuring.
2. Run `cgb hardware` and keep the fingerprint.
3. Run the same task, model, precision, batch, repeats, and seed you want compared:

   ```bash
   cgb run --synthetic --task eurosat-rgb --model numpy-baseline --precision fp32 --device cpu --json-out run.json
   ```

4. Open a pull request that includes the JSON and the board name in the description. Say whether energy came from RAPL or an external meter.
5. Do not commit datasets, checkpoints, or credentials.

Results from different CPU models belong in separate files. The report command will show each fingerprint once.

## Models and tasks

- A task is a frozen shape: kind, height, width, bands, class count, and ground sample distance. `--synthetic` generates pixels from that spec. Real chips are passed with `--chips` and are not downloaded by the tool.
- A model is a CPU `prepare` / `predict` pair. INT8 models must call out calibration in `prepare` and keep FP32 weights tied to the same initialiser as the reference.
- Add tests for output shape, determinism under a fixed seed, and rejected shapes.
- Keep new dependencies optional only if the default `pytest` run still passes offline on a CPU.

## Measurement changes

Latency is batch wall time divided by batch size. Throughput uses the mean of those per-tile samples. Cost uses the p50, the task area, and `--usd-per-cpu-hour`. If you change a formula, change `cpu_geoai_bench.metrics` and the matching test in the same commit, and update the table in `README.md`.
