"""A player's spec (a bot's name, a checkpoint's path) in a short form, for a
line that names both sides' players: a checkpoint's last path parts (its run
and file), a bot's name as it is."""

from pathlib import PurePath

SHORT_PARTS = 3  # a checkpoint's last parts: <run>/evaluations/<decisions>.pt, <league>/<player>/last.pt


def shortSpec(spec: str) -> str:
    """The spec's short form."""
    return str(PurePath(*PurePath(spec).parts[-SHORT_PARTS:])) if spec else spec
