"""Policies: whatever chooses a side's actions (doc/rl-review.md R6.2).

Every policy implements `Policy` (base.py): `side`, `act(env, rng) -> action`
and `readsBelief`. Scripted rules and trained networks are interchangeable:

    rl/policies/
      base.py               the Policy interface
      random_policy.py      RandomPolicy (either side)
      jack/                 ShortestPathJack, WanderJack, EvasiveJack
      police/               HeuristicPolice
      trained_policy.py     TrainedPolicy: a checkpointed network
      policy_mix.py         PolicyMix: one of several policies per episode (the league's opponent mix)
      board.py              board facts the scripted policies share

`make(side, spec)` turns a name ("evasive") or a checkpoint path ("…/best.pt")
into a policy; that's what `--police`, `jack` in config/play.toml etc. accept.
"""

from rl.paths import checkpointPath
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


def make(side: Side, spec: str, greedy: bool = False) -> Policy:
    """A policy for `side`: a scripted one by name, or a checkpoint (.pt)."""
    side = Side(side)
    if spec.endswith(".pt"):
        from rl.policies.trained_policy import TrainedPolicy  # torch only when needed

        policy = TrainedPolicy(checkpointPath(spec), greedy=greedy)
        if policy.side != side:
            raise ValueError(f"{spec} plays {policy.side.value}, not {side.value}")
        return policy
    if spec not in REGISTRY[side]:
        raise ValueError(f"no {side.value} policy {spec!r}; choose from {names(side)} or a checkpoint .pt")
    return REGISTRY[side][spec]()
