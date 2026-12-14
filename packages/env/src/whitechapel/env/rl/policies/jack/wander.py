import random

from whitechapel.core.policy_registry import POLICIES
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.rl.game_facts import hideoutSpot, jackSpot
from whitechapel.env.rl.policies import board
from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.policies.jack.scripted_jack import ScriptedJack
from whitechapel.env.rl.policies.jack.shortest_path import homeward
from whitechapel.env.rl.side import Side


@POLICIES.register(Side.jack, "wander")
class WanderJack(ScriptedJack):
    """Random normal moves while he has moves to spare, then straight home: a Jack
    who hides where he's going. `slack`: spare moves he keeps in reserve."""

    def __init__(self, side: Side = Side.jack, slack: int = 0):
        super().__init__(side)
        self.slack = slack

    def chooseMove(self, env: GameView, rng: random.Random, moves: list[int], legal: list[int]) -> int:
        normal = [a for a in moves if env.encoding.jack.moveKind(a) == MoveKind.normal]
        if not normal:  # no normal move: straight home, as ShortestPathJack
            return homeward(env, rng, legal)
        here, home = jackSpot(env.game), hideoutSpot(env.game)
        if board.movesLeftAfterThis(env) > loadBoard().spotDistances[here, home] + self.slack:
            return rng.choice(normal)
        return homeward(env, rng, legal)
