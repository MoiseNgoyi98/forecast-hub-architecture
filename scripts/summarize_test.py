"""Summarise the single test evaluation (reads stored results only, never the panel).

Usage (from the project root, after scripts/evaluate_test.py):
    python scripts/summarize_test.py

Same as ``python -m src.interfaces.cli summarize-test``; see
src/interfaces/commands/holdout.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["summarize-test", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
