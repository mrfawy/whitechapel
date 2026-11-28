from dataclasses import dataclass


@dataclass
class MatchResult:
    """The outcome of an evaluation match between one Jack and one police player."""

    games: int
    jackWins: int
    arrests: int

    @property
    def jackScore(self) -> float:
        return self.jackWins / self.games if self.games else 0.0
