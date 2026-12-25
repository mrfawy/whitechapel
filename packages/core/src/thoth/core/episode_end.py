from dataclasses import dataclass

from thoth.core.side import Side

WON, DRAWN, LOST = 1.0, 0.5, 0.0  # a side's score of an episode, as its win rate counts it


@dataclass(frozen=True)
class EpisodeEnd:
    """How a finished episode ended, as the trainer counts it: who won (None:
    a draw, which a game without one never ends in), and which of the game's
    own metrics (`Game.metrics` after "win") it met (Whitechapel: "arrest"
    when Jack was arrested)."""

    winner: Side | None
    hits: frozenset[str] = frozenset()

    def score(self, side: Side) -> float:
        """The side's share of the episode won: 1 for a win, 0 for a loss, and
        half for a draw, so a win rate counts a draw as half a win."""
        if self.winner is None:
            return DRAWN
        return WON if self.winner == side else LOST

    def outcomeSign(self, side: Side) -> float:
        """+1 for the winner, -1 for the loser, 0 for either side after a draw: the outcome reward's sign."""
        return 2.0 * self.score(side) - 1.0
