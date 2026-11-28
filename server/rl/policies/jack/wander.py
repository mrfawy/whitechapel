import random

from rl.common import Side
from rl.env import WhitechapelEnv
from rl.policies import board
from rl.policies.base import Policy
from rl.policies.jack.shortest_path import ShortestPathJack, homeward


class WanderJack(Policy):
    """Random normal moves while he has moves to spare, then straight home: a Jack
    who hides where he's going. `slack`: spare moves he keeps in reserve."""

    def __init__(self, slack: int = 0):
        super().__init__(Side.jack)
        self.slack = slack

    def act(self, env: WhitechapelEnv, rng: random.Random) -> int:
        legal = env.legalActions()
        S, tf = env.encoding.S, env.game.trackingFacade
        if env.encoding.DECLARE in legal:
            return env.encoding.DECLARE
        normal = [a for a in legal if a < S]
        if not normal:
            return ShortestPathJack().act(env, rng)
        here, home = tf.getJackLoc().idx, tf.getJackGoal().idx
        if board.movesLeftAfterThis(env) > board.distances(env)[here, home] + self.slack:
            return rng.choice(normal)
        return homeward(env, rng, legal)
