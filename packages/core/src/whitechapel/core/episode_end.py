from dataclasses import dataclass

from whitechapel.core.side import Side


@dataclass(frozen=True)
class EpisodeEnd:
    """How a finished episode ended, as the trainer counts it: who won (None: a
    draw, half a win for each side), and which of the game's own metrics
    (`Game.metrics` after "win") it met (Whitechapel: "arrest" when Jack was
    arrested)."""

    winner: Side | None
    hits: frozenset[str] = frozenset()
