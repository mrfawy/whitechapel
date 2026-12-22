import functools

from whitechapel import agents
from whitechapel.core.game import Game
from whitechapel.core.policy import Policy
from whitechapel.core.side import Side
from whitechapel.toy.toy import GAME
from whitechapel.train.policy_maker import PolicyMaker


class CachedPolicies:
    """Stands in for agents.makePolicy inside the league of `game` (the toy chase
    unless given): the same real policy for the same seat and spec, made once.
    Loading a network costs ~60 ms and the league makes one per player for
    every match and every training mix; with scripted matches and training
    nothing plays them, so sharing is harmless.

    `made` counts the policies actually made."""

    def __init__(self, game: Game = GAME, makePolicy: PolicyMaker | None = None):
        self.makePolicy: PolicyMaker = makePolicy or functools.partial(agents.makePolicy, game)
        self.cache: dict[tuple[str, str], Policy] = {}
        self.made = 0

    def __call__(self, side: Side, spec: str) -> Policy:
        key = (side.value, spec)
        if key not in self.cache:
            self.cache[key] = self.makePolicy(side, spec)
            self.made += 1
        return self.cache[key]
