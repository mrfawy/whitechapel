from typing import Protocol

from whitechapel.research.contracts.applied import Applied
from whitechapel.research.contracts.unit import Unit


class Applier(Protocol):
    """Starts the next unit at a commit and confirms it runs there."""

    def apply(self, unit: Unit, commit: str) -> Applied: ...
