"""Refit the final models on train + validation and evaluate them once on the test period.

Usage (from the project root, on the commit tagged by configs/test.yaml):
    python scripts/evaluate_test.py --unlock-test [--resume]

Same as ``python -m src.interfaces.cli evaluate-test``; see
src/interfaces/commands/holdout.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["evaluate-test", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
