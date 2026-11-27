"""A registry of builders looked up by name.

Code that creates objects from a configuration name (models, baselines) asks a
registry instead of testing the name in an if/else: a new kind of object is a
new registered builder, and the code that creates objects does not change.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")
Builder = TypeVar("Builder", bound=Callable)


class Registry(Generic[T]):
    """Builders of ``T`` registered under one or more names.

    Args:
        kind: What the registry builds, used in error messages ("model").
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._builders: dict[str, Callable[..., T]] = {}

    def register(self, *names: str) -> Callable[[Builder], Builder]:
        """Decorator registering a builder under ``names``.

        Raises:
            ValueError: if a name is already registered.
        """

        def decorate(builder: Builder) -> Builder:
            for name in names:
                if name in self._builders:
                    raise ValueError(f"The {self.kind} '{name}' is already registered.")
                self._builders[name] = builder
            return builder

        return decorate

    def names(self) -> list[str]:
        """Registered names, sorted."""
        return sorted(self._builders)

    def create(self, name: str, *args, **kwargs) -> T:
        """Build the object registered as ``name``.

        Raises:
            ValueError: if no builder is registered under ``name``.
        """
        if name not in self._builders:
            raise ValueError(f"Unknown {self.kind} '{name}'; known: {self.names()}.")
        return self._builders[name](*args, **kwargs)
