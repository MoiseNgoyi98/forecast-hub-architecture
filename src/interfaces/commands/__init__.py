"""The commands of the command-line interface, registered when this package is imported."""

from src.interfaces.commands import (  # noqa: F401  (registers the commands)
    analysis,
    data,
    environment,
    holdout,
    models,
    serving,
    studies,
    train,
)
from src.interfaces.commands.base import COMMANDS, Command, register

__all__ = ["COMMANDS", "Command", "register"]
