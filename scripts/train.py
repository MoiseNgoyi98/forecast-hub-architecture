"""Train a model on the train period and evaluate it on the validation origins.

Usage (from the project root):
    python scripts/train.py --model gru --group B [--official]

Same as ``python -m src.interfaces.cli train``; see src/interfaces/commands/train.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces.cli import main as cli_main


def main() -> int:
    return cli_main(["train", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
