"""Audit the raw Favorita data and write numbers, tables, figures and a report.

Usage (from the project root):
    python scripts/run_audit.py

Same as ``python -m src.interfaces.cli audit``; see src/interfaces/commands/data.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["audit", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
