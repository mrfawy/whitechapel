from dataclasses import dataclass

from whitechapel.research.contracts.unit import Unit


@dataclass(frozen=True)
class Applied:
    """A unit started at a commit, confirmed in what it runs."""

    unit: Unit
    commit: str
