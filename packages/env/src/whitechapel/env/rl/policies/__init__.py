"""Policies: whatever chooses a side's actions (doc/rl-review.md R6.2).

Every policy implements `Policy` (base.py): `side`, `act(env, rng) -> action`
and `reads`. Scripted rules and trained networks are interchangeable:

    env/rl/policies/
      base.py               the Policy interface
      random_policy.py      RandomPolicy (either side)
      jack/                 ShortestPathJack, WanderJack, EvasiveJack
      police/               HeuristicPolice; CheaterPolice, a benchmark that knows Jack's spot and hideout
      board.py              board facts the scripted policies share

`make(side, name)` turns a scripted policy's name ("evasive") into a policy;
`names(side)` lists the players, and `benchmark(side)` names the side's
benchmark, which knows what its side can't and so is never a player. A
trained network is a policy too (agents/trained_policy.py): `agents.makePolicy`
takes a name or a checkpoint path, as `--police`, `jack` in packages/ui/config/play.toml etc. do.
"""

from whitechapel.env.rl.policies.base import Policy
from whitechapel.env.rl.policies.jack import JACK_POLICIES
from whitechapel.env.rl.policies.police import POLICE_BENCHMARKS, POLICE_POLICIES
from whitechapel.env.rl.side import Side

REGISTRY = {Side.jack: JACK_POLICIES, Side.police: POLICE_POLICIES}
BENCHMARKS = {Side.jack: {}, Side.police: POLICE_BENCHMARKS}

__all__ = ["BENCHMARKS", "REGISTRY", "Policy", "benchmark", "make", "names"]


def names(side: Side) -> list[str]:
    """The scripted policies of a side, by name."""
    return sorted(REGISTRY[Side(side)])


def benchmark(side: Side) -> str | None:
    """The side's benchmark, by name; None if it has none."""
    return next(iter(BENCHMARKS[Side(side)]), None)


def make(side: Side, name: str) -> Policy:
    """A scripted policy for `side`, by name: a player or the side's benchmark."""
    side = Side(side)
    known = {**REGISTRY[side], **BENCHMARKS[side]}
    if name not in known:
        raise ValueError(f"no {side.value} policy {name!r}; choose from {sorted(known)} or a checkpoint .pt")
    return known[name]()
