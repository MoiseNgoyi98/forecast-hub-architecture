"""Summarise the feature ablation on the validation origins.

Usage (from the project root):
    python scripts/analyze_ablation.py

Same as ``python -m src.interfaces.cli ablation --summary-only``; see
src/interfaces/commands/studies.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["ablation", "--summary-only", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
