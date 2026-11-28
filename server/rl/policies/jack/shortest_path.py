import random
from typing import List

from rl.common import Side
from rl.env import WhitechapelEnv
from rl.policies import board
from rl.policies.base import Policy


def homeward(env: WhitechapelEnv, rng: random.Random, legal: List[int]) -> int:
    """The legal move whose destination is closest to the hideout; normal moves
    win ties (tokens are saved), random among equals."""
    S, dist = env.encoding.S, board.distances(env)
    home = env.game.trackingFacade.getJackGoal().idx
    moves = [a for a in legal if a < 3 * S]
    rng.shuffle(moves)
    return min(moves, key=lambda a: (dist[a % S, home], a // S))


class ShortestPathJack(Policy):
    """Heads straight home by normal moves (alley/coach only when no normal move
    gets closer) and declares the moment he can."""

    def __init__(self):
        super().__init__(Side.jack)

    def act(self, env: WhitechapelEnv, rng: random.Random) -> int:
        legal = env.legalActions()
        if env.encoding.DECLARE in legal:
            return env.encoding.DECLARE
        if not any(a < 3 * env.encoding.S for a in legal):
            return rng.choice(legal)
        return homeward(env, rng, legal)
