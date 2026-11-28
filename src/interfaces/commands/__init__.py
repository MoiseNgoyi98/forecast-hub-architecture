"""The commands of the command-line interface, registered when this package is imported."""

from src.interfaces.commands import train  # noqa: F401  (registers the command)
from src.interfaces.commands.base import COMMANDS, Command, register

__all__ = ["COMMANDS", "Command", "register"]
