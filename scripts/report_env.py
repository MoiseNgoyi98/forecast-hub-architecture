"""Write the environment and compute-budget documents from the run registry.

Usage (from the project root):
    python scripts/report_env.py

Same as ``python -m src.interfaces.cli report-env``; see
src/interfaces/commands/environment.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["report-env", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
