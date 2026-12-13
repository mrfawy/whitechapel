"""Policies: whatever chooses a side's actions (doc/rl-review.md R6.2).

Every scripted policy is a `ScriptedPolicy` (core/scripted_policy.py) reading a
`GameView` (game_view.py): `side`, `act(env, rng) -> action` and `reads`.
Scripted rules and trained networks are interchangeable:

    env/rl/policies/
      game_view.py          what a policy reads: the RL env, or a play session's TurnView
      random_policy.py      RandomPolicy (either side)
      jack/                 ShortestPathJack, WanderJack, EvasiveJack
      police/               HeuristicPolice; CheaterPolice, which knows Jack's spot and hideout
      board.py              board facts the scripted policies share

Each scripted policy registers itself by side and name (`@POLICIES.register`,
core/policy_registry.py), and importing this package registers them all.
`agents.makePolicy` makes one by name, or loads a checkpoint; which of them a
league plays, copies or measures against is in its config.
"""

from whitechapel.env.rl.policies import jack, police, random_policy

__all__ = ["jack", "police", "random_policy"]
