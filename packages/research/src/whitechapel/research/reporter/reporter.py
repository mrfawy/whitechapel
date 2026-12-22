from pathlib import Path
from typing import Protocol

from whitechapel.research.contracts.unit import Unit


class Reporter(Protocol):
    """Writes the note a person reads after a unit; returns its path."""

    def note(self, unit: Unit) -> Path: ...
