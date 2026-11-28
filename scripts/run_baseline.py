"""Evaluate the simple baselines on the validation period.

Usage (from the project root):
    python scripts/run_baseline.py [--official]

Same as ``python -m src.interfaces.cli baseline``; see src/interfaces/commands/models.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["baseline", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
