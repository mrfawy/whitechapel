import random

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.rl.game_facts import hideoutSpot, jackSpot
from whitechapel.env.rl.policies import board
from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.policies.jack.shortest_path import ShortestPathJack, homeward
from whitechapel.env.rl.side import Side


@POLICIES.register(Side.jack, "wander")
class WanderJack(ScriptedPolicy[GameView]):
    """Random normal moves while he has moves to spare, then straight home: a Jack
    who hides where he's going. `slack`: spare moves he keeps in reserve."""

    def __init__(self, side: Side = Side.jack, slack: int = 0):
        super().__init__(side)
        self.slack = slack

    def act(self, env: GameView, rng: random.Random) -> int:
        legal = env.legalActions()
        enc = env.encoding
        if enc.jack.declare in legal:
            return enc.jack.declare
        normal = [a for a in legal if enc.jack.isMove(a) and enc.jack.moveKind(a) == MoveKind.normal]
        if not normal:
            return ShortestPathJack().act(env, rng)
        here, home = jackSpot(env.game), hideoutSpot(env.game)
        if board.movesLeftAfterThis(env) > loadBoard().spotDistances[here, home] + self.slack:
            return rng.choice(normal)
        return homeward(env, rng, legal)
