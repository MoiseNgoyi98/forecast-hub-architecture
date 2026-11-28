"""Select the 10 stores x 5 families subset and freeze it in configs/subset.yaml.

Usage (from the project root):
    python scripts/select_subset.py

Same as ``python -m src.interfaces.cli select-subset``; see src/interfaces/commands/data.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["select-subset", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
