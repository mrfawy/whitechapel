"""Policies: whatever chooses a side's actions (doc/rl-review.md R6.2).

Every policy implements `Policy` (base.py): `side`, `act(env, rng) -> action`
and `reads`. Scripted rules and trained networks are interchangeable:

    env/rl/policies/
      base.py               the Policy interface
      random_policy.py      RandomPolicy (either side)
      jack/                 ShortestPathJack, WanderJack, EvasiveJack
      police/               HeuristicPolice; CheaterPolice, which knows Jack's spot and hideout
      board.py              board facts the scripted policies share

Each scripted policy registers itself by side and name (`@registerPolicy`,
core/policy_registry.py), and importing this package registers them all.
`agents.makePolicy` makes one by name, or loads a checkpoint; which of them a
league plays, copies or measures against is in its config.
"""

from whitechapel.env.rl.policies import jack, police, random_policy
from whitechapel.env.rl.policies.base import Policy

__all__ = ["Policy", "jack", "police", "random_policy"]
