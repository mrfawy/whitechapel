from dataclasses import dataclass


@dataclass(frozen=True)
class GameCell:
    """One opponent from one seating, in games several players play alike
    (SharedGames): the opponent (a spec: a bot's name or a checkpoint), whether
    the players take the first seat, the cell's share of the games, and its
    first game's seed."""

    opponent: str
    mineFirst: bool
    weight: float
    seed: int
