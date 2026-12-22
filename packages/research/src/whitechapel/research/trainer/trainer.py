from typing import Protocol

from whitechapel.research.contracts.trainer_status import TrainerStatus
from whitechapel.research.contracts.unit import Unit


class Trainer(Protocol):
    """Runs a unit of training at a commit and judges nothing (doc/universal-trainer.md, "Trainer")."""

    def start(self, unit: Unit, commit: str) -> None:
        """Start the unit at `commit`; returns once it runs."""
        ...

    def status(self, unit: Unit) -> TrainerStatus:
        """Running, done, or failed with the reason."""
        ...

    def recordedCommit(self, unit: Unit) -> str | None:
        """The commit the unit runs at, as it recorded it (None until it has)."""
        ...
