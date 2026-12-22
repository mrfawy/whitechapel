from dataclasses import dataclass
from typing import TypeVar

from whitechapel.core.game import Game
from whitechapel.core.population import Population

T = TypeVar("T")  # what is seated: a spec, or a league player


@dataclass(frozen=True)
class MatchJob:
    """An evaluation match to play: a player on the game's first seat and one on
    its second, by spec (a bot name or a checkpoint path), `games` whole games
    from seed `seed` on."""

    firstSpec: str
    secondSpec: str
    games: int
    seed: int


def seatings(game: Game, mine: Population) -> tuple[bool, ...]:
    """How a match of a `mine` player against one of its opponents is seated:
    True where mine takes the first seat. An asymmetric game has one seating
    (its population's seat); a symmetric one has both, each way round, so the
    first move's advantage cancels."""
    if game.symmetric:
        return (True, False)
    return (mine.plays(game.sides[0]),)


def seated(mine: T, theirs: T, *, mineFirst: bool) -> tuple[T, T]:
    """A match's two players (specs, or the league's players) in seat order."""
    return (mine, theirs) if mineFirst else (theirs, mine)


def shareOf(games: int, seatings: int, index: int) -> int:
    """The games of the `index`th of a pair's seatings: `games` split between
    them, the first taking the odd one."""
    return games // seatings + (1 if index < games % seatings else 0)
