from dataclasses import dataclass

from thoth.train.estimate import Estimate


@dataclass(frozen=True)
class Entrant:
    """An agent a version added to its population's members: its name
    (specName) and, a promoted one, its score against the mix it beat (an anchor: None)."""

    agent: str
    score: Estimate | None = None
