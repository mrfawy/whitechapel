"""Policies: whatever chooses a side's actions (doc/rl-review.md R6.2).

Every policy implements `Policy` (base.py): `side`, `act(env, rng) -> action`
and `readsBelief`. Scripted rules and trained networks are interchangeable:

    rl/policies/
      base.py               the Policy interface
      random_policy.py      RandomPolicy (either side)
      jack/                 ShortestPathJack, WanderJack, EvasiveJack
      police/               HeuristicPolice
      policy_mix.py         PolicyMix: one of several policies per episode (the league's opponent mix)
      board.py              board facts the scripted policies share

`make(side, name)` turns a scripted policy's name ("evasive") into a policy. A
trained network is a policy too (agents/trained_policy.py): `agents.makePolicy`
takes a name or a checkpoint path, as `--police`, `jack` in config/play.toml etc. do.
"""

from rl.policies.base import Policy
from rl.policies.jack import JACK_POLICIES
from rl.policies.police import POLICE_POLICIES
from rl.policies.policy_mix import PolicyMix
from rl.side import Side

REGISTRY = {Side.jack: JACK_POLICIES, Side.police: POLICE_POLICIES}

__all__ = ["REGISTRY", "Policy", "PolicyMix", "make", "names"]


def names(side: Side) -> list[str]:
    """The scripted policies of a side, by name."""
    return sorted(REGISTRY[Side(side)])


def make(side: Side, name: str) -> Policy:
    """A scripted policy for `side`, by name."""
    side = Side(side)
    if name not in REGISTRY[side]:
        raise ValueError(f"no {side.value} policy {name!r}; choose from {names(side)} or a checkpoint .pt")
    return REGISTRY[side][name]()
