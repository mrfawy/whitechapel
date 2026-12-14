import random
from abc import abstractmethod

from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.side import Side


class ScriptedJack(ScriptedPolicy[GameView]):
    """A scripted Jack: declares his escape the moment he can; with no move to
    choose, any legal action; otherwise the move his rules choose (`chooseMove`)."""

    def __init__(self, side: Side = Side.jack):
        super().__init__(side)

    def act(self, env: GameView, rng: random.Random) -> int:
        legal = env.legalActions()
        actions = env.encoding.jack
        if actions.declare in legal:
            return actions.declare
        moves = [a for a in legal if actions.isMove(a)]
        if not moves:
            return rng.choice(legal)
        return self.chooseMove(env, rng, moves, legal)

    @abstractmethod
    def chooseMove(self, env: GameView, rng: random.Random, moves: list[int], legal: list[int]) -> int:
        """One of `moves` (his legal moves, at least one, in `legal`'s order)."""
