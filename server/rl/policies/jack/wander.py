import random

from components.track.move_kind import MoveKind
from rl.game_facts import hideoutSpot, jackSpot
from rl.policies import board
from rl.policies.base import Policy
from rl.policies.game_view import GameView
from rl.policies.jack.shortest_path import ShortestPathJack, homeward
from rl.side import Side


class WanderJack(Policy):
    """Random normal moves while he has moves to spare, then straight home: a Jack
    who hides where he's going. `slack`: spare moves he keeps in reserve."""

    def __init__(self, slack: int = 0):
        super().__init__(Side.jack)
        self.slack = slack

    def act(self, env: GameView, rng: random.Random) -> int:
        legal = env.legalActions()
        enc = env.encoding
        if enc.DECLARE in legal:
            return enc.DECLARE
        normal = [a for a in legal if enc.isJackMove(a) and enc.jackMoveKind(a) == MoveKind.normal]
        if not normal:
            return ShortestPathJack().act(env, rng)
        here, home = jackSpot(env.game), hideoutSpot(env.game)
        if board.movesLeftAfterThis(env) > board.distances(env)[here, home] + self.slack:
            return rng.choice(normal)
        return homeward(env, rng, legal)
