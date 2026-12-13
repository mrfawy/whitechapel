"""The police's scripted policies; importing them registers each by name
(core/policy_registry.py). The cheater knows what the police can't: a benchmark,
which a league measures against and never plays."""

from whitechapel.env.rl.policies.police import cheater, heuristic

__all__ = ["cheater", "heuristic"]
