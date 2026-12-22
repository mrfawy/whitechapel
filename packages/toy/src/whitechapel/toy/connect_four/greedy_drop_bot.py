import random

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.toy.connect_four.connect_four_board import COLUMNS, cell, fourInARow, landingRow
from whitechapel.toy.connect_four.connect_four_env import ConnectFourEnv
from whitechapel.toy.connect_four.connect_four_seat import ConnectFourSeat

CENTRE = COLUMNS // 2


@POLICIES.register(ConnectFourSeat.red, "greedy")
@POLICIES.register(ConnectFourSeat.yellow, "greedy")
class GreedyDropBot(ScriptedPolicy[ConnectFourEnv]):
    """Wins at once if it can, else blocks the other seat's win, else plays
    nearest the centre (ties drawn from `rng`); either seat."""

    def act(self, env: ConnectFourEnv, rng: random.Random) -> int:
        moves = env.legalActions()
        mine, theirs = env.toMove.value, env.toMove.opponent.value
        for owner in (mine, theirs):  # a win first, then a block
            winning = [column for column in moves if _wins(env, column, owner)]
            if winning:
                return rng.choice(winning)
        nearest = min(abs(column - CENTRE) for column in moves)
        return rng.choice([column for column in moves if abs(column - CENTRE) == nearest])


def _wins(env: ConnectFourEnv, column: int, owner: str) -> bool:
    """Whether a disc of `owner`'s dropped into `column` would make four in a row."""
    row = landingRow(env.heights, column)
    if row is None:
        return False
    grid = list(env.grid)
    grid[cell(column, row)] = owner
    return fourInARow(grid, column, row)
