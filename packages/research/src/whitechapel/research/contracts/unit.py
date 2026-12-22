from dataclasses import dataclass

from whitechapel.research.contracts.unit_kind import UnitKind


@dataclass(frozen=True)
class Unit:
    """One unit of training: its league, its kind, and its number in that league
    (warm-up rounds and generations are counted apart)."""

    league: str
    kind: UnitKind
    number: int

    @property
    def label(self) -> str:
        """e.g. "fast5 generation 3", for notes and logs."""
        kind = "warm-up round" if self.kind == UnitKind.warmupRound else "generation"
        return f"{self.league} {kind} {self.number}"
