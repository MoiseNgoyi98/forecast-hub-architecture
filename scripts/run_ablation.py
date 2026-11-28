"""Run the pre-registered feature ablation on the validation origins.

Usage (from the project root):
    python scripts/run_ablation.py [--models gru lgbm] [--resume]

Same as ``python -m src.interfaces.cli ablation --runs-only``; see
src/interfaces/commands/studies.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["ablation", "--runs-only", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
