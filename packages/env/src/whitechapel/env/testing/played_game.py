from dataclasses import dataclass

from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.side import Side


@dataclass
class PlayedGame:
    """A finished episode (env/testing/whole_game.py): every action in order, each side's
    total reward, and how it ended."""

    actions: list[tuple[Side, int]]
    rewards: dict[Side, float]
    outcome: Outcome
    winner: Side
