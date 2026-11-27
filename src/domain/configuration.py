"""Pure operations on configuration dictionaries: fingerprint and overrides.

Reading the YAML files is done by ``src.infrastructure.config``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any


def config_hash(config: dict[str, Any]) -> str:
    """Short, order-independent fingerprint of a configuration.

    Stored next to every score so a result can be traced back to the exact
    settings that produced it. Dates and other non-JSON values hash by their
    string form.
    """
    text = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def apply_overrides(
    config: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    """Copy of ``config`` with dotted-path values replaced, e.g. ``{"model.hidden_size": 64}``.

    Only existing keys can be overridden, so a typo fails instead of silently
    adding an unused setting.

    Raises:
        KeyError: if a path does not exist in ``config``.
    """
    updated = copy.deepcopy(config)
    for path, value in overrides.items():
        *parents, leaf = path.split(".")
        node = updated
        for key in parents:
            if not isinstance(node, dict) or key not in node:
                raise KeyError(f"Unknown config path '{path}'.")
            node = node[key]
        if not isinstance(node, dict) or leaf not in node:
            raise KeyError(f"Unknown config path '{path}'.")
        node[leaf] = value
    return updated
