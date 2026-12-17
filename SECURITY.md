# Security

## Supported versions

| Version | Status |
| --- | --- |
| 0.1.x | Supported |

## Reporting a vulnerability

Report a vulnerability through GitHub private vulnerability reporting on [Priahi/cpu-geoai-bench](https://github.com/Priahi/cpu-geoai-bench/security/advisories/new).

Include the version, the file or command, and a short description of the impact. Do not open a public issue for an unfixed vulnerability.

## What this tool does with data

`cpu-geoai-bench` reads local ONNX files, local chip files, and, when permitted, Intel RAPL counters under `/sys/class/powercap/intel-rapl`. It does not send model bytes, chips, or measurements off the machine.

NumPy chip loads use `allow_pickle=False`. An ONNX graph is executed by ONNX Runtime. Benchmark only models you trust. A model file is a program.

Do not commit datasets, checkpoints, credentials, or private imagery.

## Scope

Reports about untrusted ONNX execution, chip parsing, and dependency updates are in scope. Reports that require a user to pass a model or a path they already chose to run are usually expected behavior. Say so in the report if you think the handling is still wrong.
