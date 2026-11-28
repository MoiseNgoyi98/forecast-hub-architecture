"""Model analysis on the stored forecasts (test period, plus validation for two open questions).

Usage (from the project root, after scripts/evaluate_test.py and scripts/summarize_test.py):
    python scripts/run_analysis.py

Same as ``python -m src.interfaces.cli analysis``; see
src/interfaces/commands/analysis.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["analysis", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
