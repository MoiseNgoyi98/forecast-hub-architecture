"""Command: one runnable action of the project behind the command-line interface.

Each action (train a run, build the panel, summarize the test results) is one
class with a name, a help line, its options and a ``run`` method. Commands are
registered by name (ADR 0006); the command-line interface builds one
sub-command per registered command, so a new action is a new class and the
interface does not change.

A command imports its use cases and adapters inside ``run``: listing the
commands or printing their help then loads no framework, and a training run
loads only the framework of its model (one OpenMP runtime per process).
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod

from src.domain.registry import Registry


class Command(ABC):
    """A named action with its command-line options."""

    name: str
    help: str

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Declare the options of the command; none by default."""

    @abstractmethod
    def run(self, args: argparse.Namespace) -> int:
        """Carry out the action with the parsed options; returns the exit code."""


COMMANDS: Registry[Command] = Registry("command")


def register(command_class: type[Command]) -> type[Command]:
    """Class decorator registering a command under its ``name``.

    Raises:
        ValueError: if another command already has that name.
    """
    COMMANDS.register(command_class.name)(command_class)
    return command_class
