from dataclasses import dataclass

from whitechapel.core.side import Side


@dataclass(frozen=True)
class MatchJob:
    """An evaluation match to play: a player of the game's first side and one of
    its second, by spec (a bot name or a checkpoint path), `games` whole games
    from seed `seed` on."""

    firstSpec: str
    secondSpec: str
    games: int
    seed: int


def inOrder(side: Side, first: Side, mine: str, theirs: str) -> tuple[str, str]:
    """A match's specs in the game's order: `mine` plays `side`, `theirs` the other side."""
    return (mine, theirs) if side == first else (theirs, mine)
