#!/usr/bin/env python3
"""Run the AirDrive Wave 2 offline desktop benchmark/regression suite.

Thin executable wrapper around ``airdrive.benchmarks``. The suite is
deterministic and offline-safe: no network, no real desktop input, and zero
model calls. See ``--list-live`` for the separate manual/live evaluation
prompts.

Examples (run from the repository root)::

    .venv\\Scripts\\python.exe scripts\\run_benchmarks.py
    .venv\\Scripts\\python.exe scripts\\run_benchmarks.py --json --out bench.json
    .venv\\Scripts\\python.exe scripts\\run_benchmarks.py --markdown --out bench.md
    .venv\\Scripts\\python.exe scripts\\run_benchmarks.py --fail-under 0.95
    .venv\\Scripts\\python.exe scripts\\run_benchmarks.py --case routing-simple-task-goes-fast

Exit codes: 0 when every case passed and ``--fail-under`` is met, 1 when a
case failed or the pass rate is below ``--fail-under``, 2 for usage errors.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from airdrive import benchmarks  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    return benchmarks.main(sys.argv[1:] if argv is None else argv, prog="run_benchmarks.py")


if __name__ == "__main__":
    raise SystemExit(main())
