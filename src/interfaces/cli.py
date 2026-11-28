"""The command-line interface of the project: one sub-command per registered command.

Usage (from the project root):
    python -m src.interfaces.cli --list
    python -m src.interfaces.cli <command> [options]
    python -m src.interfaces.cli <command> --help

Every run of a command is logged with its name, its options and its duration.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence

from src.interfaces.commands import COMMANDS, Command

PROG = "python -m src.interfaces.cli"
LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"
# Parser entries that select the command rather than configure it.
SELECTION_KEYS = ("list", "command", "handler")

# Named explicitly: run with ``python -m``, the module is called "__main__".
logger = logging.getLogger("src.interfaces.cli")


def build_parser() -> argparse.ArgumentParser:
    """The parser with one sub-command per registered command."""
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__.splitlines()[0])
    parser.add_argument(
        "--list", action="store_true", help="list the commands and exit"
    )
    commands = parser.add_subparsers(dest="command", metavar="<command>")
    for name in COMMANDS.names():
        command = COMMANDS.create(name)
        sub = commands.add_parser(name, help=command.help, description=command.help)
        command.add_arguments(sub)
        sub.set_defaults(handler=command)
    return parser


def command_list() -> str:
    """One line per command: name and help."""
    width = max(len(name) for name in COMMANDS.names())
    return "\n".join(
        f"{name:<{width}}  {COMMANDS.create(name).help}" for name in COMMANDS.names()
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv`` (the process arguments by default), run the command, return its exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list:
        print(command_list())
        return 0
    if args.command is None:
        parser.print_usage(sys.stderr)
        return 2

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    command: Command = args.handler
    options = {
        key: value for key, value in vars(args).items() if key not in SELECTION_KEYS
    }
    logger.info("%s started with %s", command.name, options)
    start = time.perf_counter()
    code = command.run(args)
    logger.info(
        "%s finished in %.1f s (exit code %d)",
        command.name,
        time.perf_counter() - start,
        code,
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
