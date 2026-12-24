from dataclasses import dataclass

from whitechapel.core.option import option


@dataclass(frozen=True)
class DecisionsOptions:
    """The settings of the tests' Decisions probe."""

    sides: list[str] = option(factory=list, helpText="the sides counted, by name (none: every side)")
    per: int = option(default=1, helpText="the games counted as one")
