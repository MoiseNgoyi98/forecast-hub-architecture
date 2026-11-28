"""Compare the baselines and the final models on the validation period.

Usage (from the project root):
    python scripts/compare_models.py [--runs naive_lag364 gru_B lgbm_B]

Same as ``python -m src.interfaces.cli compare``; see
src/interfaces/commands/studies.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["compare", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
