from collections.abc import Callable

import agents
from rl.policies import Policy
from rl.side import Side


class CachedPolicies:
    """Stands in for agents.makePolicy inside the league: the same real policy for
    the same side and spec, made once. Loading a network costs ~60 ms and the
    league makes one per player for every match and every training mix; with
    scripted matches and training nothing plays them, so sharing is harmless.

    `made` counts the policies actually made."""

    def __init__(self, makePolicy: Callable[[Side, str], Policy] = agents.makePolicy):
        self.makePolicy = makePolicy
        self.cache: dict[tuple[Side, str], Policy] = {}
        self.made = 0

    def __call__(self, side: Side, spec: str) -> Policy:
        key = (Side(side), spec)
        if key not in self.cache:
            self.cache[key] = self.makePolicy(side, spec)
            self.made += 1
        return self.cache[key]
