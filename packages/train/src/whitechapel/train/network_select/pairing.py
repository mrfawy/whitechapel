from dataclasses import dataclass


@dataclass(frozen=True)
class Pairing:
    """One match of a cell of the payoff matrix: the candidates on the game's
    first seat and on its second, by id, the cell's games it plays, and whether
    the row's candidate is the one on the first seat. A cell is one pairing in
    an asymmetric game and two in a symmetric one, its pair each way round
    (payoff_matrix.py)."""

    first: str
    second: str
    games: int
    rowFirst: bool

    @property
    def name(self) -> str:
        """Its key in a round's games file, which keeps the first seat's win rate."""
        return f"{self.first} {self.second}"

    def rowWins(self, firstRate: float) -> float:
        """The row candidate's wins in it, from the first seat's win rate (a
        draw counts half for each seat, so the second seat's is the rest)."""
        return (firstRate if self.rowFirst else 1.0 - firstRate) * self.games
