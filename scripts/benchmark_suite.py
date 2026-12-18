#!/usr/bin/env python
"""Reproducible benchmark and profiling suite (Milestone 5).

    .venv/bin/python scripts/benchmark_suite.py --full  --output-dir validation
    .venv/bin/python scripts/benchmark_suite.py --quick --output-dir /tmp/bench

--full (default) writes validation/m5_benchmarks.{json,md}; --quick skips MD and writes
validation/m5_benchmarks_quick.{json,md} unless --stem is given. See
src/fabricabio/benchmarks.py for what is measured.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fabricabio.benchmarks import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
