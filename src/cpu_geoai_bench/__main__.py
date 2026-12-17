"""Allow `python -m cpu_geoai_bench`."""

import sys

from cpu_geoai_bench.cli import main

if __name__ == "__main__":
    sys.exit(main())
