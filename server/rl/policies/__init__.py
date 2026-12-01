"""Policies: whatever chooses a side's actions (doc/rl-review.md R6.2).

Every policy implements `Policy` (base.py): `side`, `act(env, rng) -> action`
and `readsBelief`. Scripted rules and trained networks are interchangeable:

    rl/policies/
      base.py          the Policy interface
      uniform.py       RandomPolicy (either side)
      jack/            ShortestPathJack, WanderJack, EvasiveJack
      police/          HeuristicPolice
      trained.py       TrainedPolicy: a checkpointed network
      mix.py           PolicyMix: one of several policies per episode (the league's opponent mix)
      board.py         board facts the scripted policies share

`make(side, spec)` turns a name ("evasive") or a checkpoint path ("…/best.pt")
into a policy; that's what `--police`, `make watch JACK=…` etc. accept.
"""

from pathlib import Path

from rl.policies.base import Policy
from rl.policies.jack import JACK_POLICIES
from rl.policies.mix import PolicyMix
from rl.policies.police import POLICE_POLICIES
from rl.side import Side

REGISTRY = {Side.jack: JACK_POLICIES, Side.police: POLICE_POLICIES}

__all__ = ["REGISTRY", "Policy", "PolicyMix", "checkpointPath", "make", "names"]
_REPO = Path(__file__).resolve().parents[3]


def names(side: Side) -> list[str]:
    """The scripted policies of a side, by name."""
    return sorted(REGISTRY[Side(side)])


def checkpointPath(spec: str) -> Path:
    """A checkpoint path as given, or relative to server/ or the repo root."""
    for p in (Path(spec), _REPO / "server" / spec, _REPO / spec):
        if p.is_file():
            return p
    raise ValueError(f"no checkpoint at {spec}")


def make(side: Side, spec: str, greedy: bool = False) -> Policy:
    """A policy for `side`: a scripted one by name, or a checkpoint (.pt)."""
    side = Side(side)
    if spec.endswith(".pt"):
        from rl.policies.trained import TrainedPolicy  # torch only when needed

        policy = TrainedPolicy(checkpointPath(spec), greedy=greedy)
        if policy.side != side:
            raise ValueError(f"{spec} plays {policy.side.value}, not {side.value}")
        return policy
    if spec not in REGISTRY[side]:
        raise ValueError(f"no {side.value} policy {spec!r}; choose from {names(side)} or a checkpoint .pt")
    return REGISTRY[side][spec]()
