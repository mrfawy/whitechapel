import functools

import agents
from core.policy import Policy
from core.side import Side
from rl.whitechapel_game import WhitechapelGame
from training.league.policy_maker import PolicyMaker


class CachedPolicies:
    """Stands in for agents.makePolicy inside the league: the same real policy for
    the same side and spec, made once. Loading a network costs ~60 ms and the
    league makes one per player for every match and every training mix; with
    scripted matches and training nothing plays them, so sharing is harmless.

    `made` counts the policies actually made."""

    def __init__(self, makePolicy: PolicyMaker | None = None):
        self.makePolicy: PolicyMaker = makePolicy or functools.partial(agents.makePolicy, WhitechapelGame())
        self.cache: dict[tuple[str, str], Policy] = {}
        self.made = 0

    def __call__(self, side: Side, spec: str) -> Policy:
        key = (side.value, spec)
        if key not in self.cache:
            self.cache[key] = self.makePolicy(side, spec)
            self.made += 1
        return self.cache[key]
