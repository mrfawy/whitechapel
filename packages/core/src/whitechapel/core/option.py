"""A config field that is also a command-line option: a config dataclass marks
its tunable fields with `option`, and core/config_options.py turns them into a
command's options and reads them back. The default and the help live on the
field, so a setting is written once: `fullBudget: bool = option(default=False,
helpText="...")`."""

from collections.abc import Callable
from dataclasses import MISSING, field
from typing import Any

HELP = "help"  # the metadata key of an option's help


def option(*, default: Any = MISSING, helpText: str = "", factory: Callable[[], Any] | None = None) -> Any:
    """A dataclass field that is an option: its default (or `factory` for a
    mutable one) and its help. The help may name `{side}` and `{opponent}`,
    filled in when the field is added for one side (`addOptions(..., side=...)`)."""
    if factory is not None:
        return field(default_factory=factory, metadata={HELP: helpText})
    return field(default=default, metadata={HELP: helpText})
