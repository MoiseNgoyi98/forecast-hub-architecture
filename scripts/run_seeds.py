"""Train each selected configuration with the stability seeds and freeze the final configs.

Usage (from the project root):
    python scripts/run_seeds.py [--resume]

Same as ``python -m src.interfaces.cli seeds``; see src/interfaces/commands/models.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["seeds", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
