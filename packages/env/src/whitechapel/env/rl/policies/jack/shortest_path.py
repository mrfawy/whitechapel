import random

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.rl.encoding import JACK_MOVE_KINDS
from whitechapel.env.rl.game_facts import hideoutSpot
from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.side import Side


def homeward(env: GameView, rng: random.Random, legal: list[int]) -> int:
    """The legal move whose destination is closest to the hideout; among equals a
    normal move, then an alley, then a coach (tokens are saved), then random."""
    enc, dist = env.encoding, loadBoard().spotDistances
    home = hideoutSpot(env.game)
    moves = [a for a in legal if enc.isJackMove(a)]
    rng.shuffle(moves)
    return min(moves, key=lambda a: (dist[enc.jackMoveSpot(a), home], JACK_MOVE_KINDS.index(enc.jackMoveKind(a))))


@POLICIES.register(Side.jack, "shortest_path")
class ShortestPathJack(ScriptedPolicy[GameView]):
    """Heads straight home by normal moves (alley/coach only when no normal move
    gets closer) and declares the moment he can."""

    def __init__(self, side: Side = Side.jack):
        super().__init__(side)

    def act(self, env: GameView, rng: random.Random) -> int:
        legal = env.legalActions()
        if env.encoding.DECLARE in legal:
            return env.encoding.DECLARE
        if not any(env.encoding.isJackMove(a) for a in legal):
            return rng.choice(legal)
        return homeward(env, rng, legal)
