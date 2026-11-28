"""Fit the feature scalers on the train period and check the training windows.

Usage (from the project root):
    python scripts/build_features.py

Same as ``python -m src.interfaces.cli build-features``; see src/interfaces/commands/data.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["build-features", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
