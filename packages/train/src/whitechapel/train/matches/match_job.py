from dataclasses import dataclass

from whitechapel.core.game import Game
from whitechapel.core.side import Side


@dataclass(frozen=True)
class MatchJob:
    """An evaluation match to play: a player of the game's first side and one of
    its second, by spec (a bot name or a checkpoint path), `games` games from
    seed `seed` on, each one `episode` of the game (None: its whole game);
    `traced`: its games recorded as a trace too (doc/telemetry.md), which the
    match returns with its tally."""

    firstSpec: str
    secondSpec: str
    games: int
    seed: int
    traced: bool = False
    episode: str | None = None

    def episodeOf(self, game: Game) -> str:
        """What one of its games is: its episode, or the game's whole game."""
        return self.episode if self.episode is not None else game.episodes[-1]


def inOrder(side: Side, first: Side, mine: str, theirs: str) -> tuple[str, str]:
    """A match's specs in the game's order: `mine` plays `side`, `theirs` the other side."""
    return (mine, theirs) if side == first else (theirs, mine)
