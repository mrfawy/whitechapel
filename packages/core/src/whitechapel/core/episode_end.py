from dataclasses import dataclass

from whitechapel.core.side import Side


@dataclass(frozen=True)
class EpisodeEnd:
    """How a finished episode ended, as the trainer counts it: who won, and
    which of the game's own metrics (`Game.metrics` after "win") it met
    (Whitechapel: "arrest" when Jack was arrested)."""

    winner: Side
    hits: frozenset[str] = frozenset()
