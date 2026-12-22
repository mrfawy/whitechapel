from dataclasses import dataclass

from whitechapel.core.side import Side


@dataclass(frozen=True)
class GameSeating:
    """One game of a probe (ProbeGames): the seat its player takes, its
    opponent's spec (a checkpoint or a bot's name), and the game's seed."""

    seat: Side
    opponent: str
    seed: int
