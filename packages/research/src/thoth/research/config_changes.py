"""What a config changes from another: each key, at any depth, whose value is
not the other's, as `a.b.c` (a key's _ and - alike, as a config file reads
them), and its value in words."""

from collections.abc import Set
from typing import Any

DEFAULT = "(left out)"  # a key the other sets and this one leaves to its default


def flattened(table: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Each value of a table at any depth, by its key's path."""
    flat: dict[str, Any] = {}
    for key, value in table.items():
        path = f"{prefix}{key.replace('_', '-')}"
        if isinstance(value, dict):
            flat |= flattened(value, f"{path}.")
        else:
            flat[path] = value
    return flat


def changes(base: dict[str, Any], table: dict[str, Any], ignored: Set[str]) -> dict[str, Any]:
    """Each key of `table` whose value is not `base`'s, and each key `base`
    sets that `table` leaves out, by its path, but those `ignored`."""
    mine, theirs = flattened(table), flattened(base)
    changed = {key: value for key, value in mine.items() if theirs.get(key) != value}
    changed |= {key: DEFAULT for key in theirs if key not in mine}
    return {key: value for key, value in sorted(changed.items()) if key not in ignored}
